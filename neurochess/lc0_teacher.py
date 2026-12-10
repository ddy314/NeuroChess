"""Official Leela Chess Zero (BT4) TensorRT FP16 teacher & batched 1-ply Q labeler."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Sequence

import chess
import numpy as np

from .lc0_decode import LC0_MOVE_TO_IDX

HistoryEntry = chess.Board | tuple[chess.Board, bool]
BoardLike = Sequence[HistoryEntry]


def _repetition_key(board: chess.Board) -> tuple:
    return (board.board_fen(), board.turn, board.castling_rights, board.ep_square)


def board_history_from_uci(
    start_fen: str,
    uci_moves: Sequence[str] = (),
    max_len: int = 8,
) -> list[tuple[chess.Board, bool]]:
    """Replay ``start_fen + uci_moves`` and return the trailing ``<= max_len`` (board, repeated_2plus) frames."""
    board = chess.Board(start_fen)
    counts: Counter = Counter()
    key = _repetition_key(board)
    counts[key] += 1
    frames: list[tuple[chess.Board, bool]] = [(board.copy(stack=False), counts[key] >= 2)]

    for uci in uci_moves:
        move = board.parse_uci(uci)
        if board.is_capture(move) or board.piece_type_at(move.from_square) == chess.PAWN:
            counts.clear()
        board.push(move)
        key = _repetition_key(board)
        counts[key] += 1
        frames.append((board.copy(stack=False), counts[key] >= 2))
        if len(frames) > max_len:
            frames.pop(0)
    return frames


def lc0_move_index(board: chess.Board, move: chess.Move) -> int | None:
    """Map a legal ``chess.Move`` to Lc0's 1,858-way canonical policy index."""
    flip = 0 if board.turn == chess.WHITE else 56
    f_sq = move.from_square ^ flip
    t_sq = move.to_square ^ flip
    if board.is_castling(move):
        if t_sq == chess.G1:
            t_sq = chess.H1
        elif t_sq == chess.C1:
            t_sq = chess.A1
    uci_stm = chess.square_name(f_sq) + chess.square_name(t_sq)
    if move.promotion in (chess.QUEEN, chess.ROOK, chess.BISHOP):
        uci_stm += chess.piece_symbol(move.promotion)
    return LC0_MOVE_TO_IDX.get(uci_stm)


def encode_lc0_classic_112(
    history: BoardLike,
    rule50_scale: float = 1.0,
    classic_turn_plane: bool = True,
) -> np.ndarray:
    """Encode trailing <=8 positions into Lc0's ``(112, 8, 8)`` classical input planes."""
    if not history:
        raise ValueError('history must contain at least one board')
    planes = np.zeros((112, 8, 8), dtype=np.float32)

    last = history[-1]
    cur_board = last[0] if isinstance(last, tuple) else last
    us = cur_board.turn
    them = not us
    flip = 0 if us == chess.WHITE else 56

    tail = list(history[-8:])
    rev = list(reversed(tail))
    oldest_item = rev[-1]
    oldest_board = oldest_item[0] if isinstance(oldest_item, tuple) else oldest_item
    for offset in range(8):
        if offset < len(rev):
            item = rev[offset]
            if isinstance(item, tuple):
                hb, rep2 = item
            else:
                hb = item
                rep2 = hb.is_repetition(2) if len(hb.move_stack) > 0 else False
        else:
            hb, rep2 = oldest_board, False
        base = offset * 13
        for sq, piece in hb.piece_map().items():
            sq_stm = sq ^ flip
            r, c = sq_stm >> 3, sq_stm & 7
            pt_idx = piece.piece_type - 1  # PAWN(1)..KING(6) -> 0..5
            p_idx = base + pt_idx + (0 if piece.color == us else 6)
            planes[p_idx, r, c] = 1.0
        if rep2:
            planes[base + 12, :, :] = 1.0

    if cur_board.has_queenside_castling_rights(us):
        planes[104, :, :] = 1.0
    if cur_board.has_kingside_castling_rights(us):
        planes[105, :, :] = 1.0
    if cur_board.has_queenside_castling_rights(them):
        planes[106, :, :] = 1.0
    if cur_board.has_kingside_castling_rights(them):
        planes[107, :, :] = 1.0
    if classic_turn_plane and us == chess.BLACK:
        planes[108, :, :] = 1.0
    planes[109, :, :] = float(min(cur_board.halfmove_clock, 99)) / float(rule50_scale)
    planes[111, :, :] = 1.0
    return planes


def _encode_child_suffix_91(history: BoardLike, child_us: chess.Color) -> np.ndarray:
    """Encode the 7 parent history frames (planes 13..103) once from ``child_us``'s POV."""
    if not history:
        raise ValueError('history must contain at least one board')
    suffix = np.zeros((91, 8, 8), dtype=np.float32)
    flip = 0 if child_us == chess.WHITE else 56

    parent_tail = list(history[-7:])
    parent_rev = list(reversed(parent_tail))
    oldest_item = parent_rev[-1]
    oldest_board = oldest_item[0] if isinstance(oldest_item, tuple) else oldest_item

    for offset in range(1, 8):
        idx = offset - 1
        if idx < len(parent_rev):
            item = parent_rev[idx]
            if isinstance(item, tuple):
                hb, rep2 = item
            else:
                hb = item
                rep2 = hb.is_repetition(2) if len(hb.move_stack) > 0 else False
        else:
            hb, rep2 = oldest_board, False
        base = idx * 13
        for sq, piece in hb.piece_map().items():
            sq_stm = sq ^ flip
            r, c = sq_stm >> 3, sq_stm & 7
            pt_idx = piece.piece_type - 1
            p_idx = base + pt_idx + (0 if piece.color == child_us else 6)
            suffix[p_idx, r, c] = 1.0
        if rep2:
            suffix[base + 12, :, :] = 1.0
    return suffix


def _encode_child_from_suffix(
    child: chess.Board,
    rep2: bool,
    suffix_91: np.ndarray,
    rule50_scale: float = 1.0,
    classic_turn_plane: bool = True,
) -> np.ndarray:
    """Assemble ``(112, 8, 8)`` planes for a 1-ply child reusing pre-encoded ``suffix_91``."""
    planes = np.zeros((112, 8, 8), dtype=np.float32)
    planes[13:104] = suffix_91

    us = child.turn
    them = not us
    flip = 0 if us == chess.WHITE else 56
    for sq, piece in child.piece_map().items():
        sq_stm = sq ^ flip
        r, c = sq_stm >> 3, sq_stm & 7
        pt_idx = piece.piece_type - 1
        p_idx = pt_idx + (0 if piece.color == us else 6)
        planes[p_idx, r, c] = 1.0
    if rep2:
        planes[12, :, :] = 1.0

    if child.has_queenside_castling_rights(us):
        planes[104, :, :] = 1.0
    if child.has_kingside_castling_rights(us):
        planes[105, :, :] = 1.0
    if child.has_queenside_castling_rights(them):
        planes[106, :, :] = 1.0
    if child.has_kingside_castling_rights(them):
        planes[107, :, :] = 1.0
    if classic_turn_plane and us == chess.BLACK:
        planes[108, :, :] = 1.0
    planes[109, :, :] = float(min(child.halfmove_clock, 99)) / float(rule50_scale)
    planes[111, :, :] = 1.0
    return planes


def extract_legal_policy(
    board: chess.Board,
    policy_vec: np.ndarray,
    is_probabilities: bool = False,
) -> tuple[list[chess.Move], np.ndarray, np.ndarray]:
    """Slice Lc0's 1,858-element policy vector to legal moves and normalize."""
    legal = list(board.legal_moves)
    if not legal:
        return [], np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    scores = np.empty(len(legal), dtype=np.float64)
    for i, mv in enumerate(legal):
        idx = lc0_move_index(board, mv)
        scores[i] = float(policy_vec[idx]) if idx is not None else (-1e9 if not is_probabilities else 0.0)

    if is_probabilities:
        probs = np.clip(scores, 0.0, None)
        s = float(probs.sum())
        probs = probs / s if s > 0.0 else np.full(len(legal), 1.0 / len(legal))
        raw = np.log(np.clip(probs, 1e-12, None))
        return legal, probs.astype(np.float32), raw.astype(np.float32)

    m = float(np.max(scores))
    exp = np.exp(np.clip(scores - m, -80.0, 0.0))
    probs = exp / max(1e-12, float(exp.sum()))
    return legal, probs.astype(np.float32), scores.astype(np.float32)


class Lc0TensorRTTeacher:
    """High-throughput batched GPU evaluator for compiled Lc0 TensorRT plans."""

    def __init__(self, plan_path: str | Path, meta_path: str | Path | None = None):
        import tensorrt as trt
        import torch

        self.plan_path = Path(plan_path)
        mpath = Path(meta_path) if meta_path is not None else self.plan_path.with_suffix('.meta.json')
        self.meta = json.loads(mpath.read_text())
        self.input_name: str = self.meta['inputs'][0]['name']
        self.input_dims = list(self.meta['inputs'][0]['dims'])
        self.policy_name: str = self.meta['policy_name']
        self.wdl_name: str | None = self.meta.get('wdl_name')
        self.mlh_name: str | None = self.meta.get('mlh_name')
        self.max_batch: int = int(self.meta.get('max_batch', 128))
        out_meta = {o['name']: o for o in self.meta['outputs']}
        self.policy_is_probs: bool = bool(out_meta[self.policy_name].get('is_probabilities', False))
        self.wdl_is_probs: bool = bool(out_meta[self.wdl_name].get('is_probabilities', True)) if self.wdl_name else True

        self._torch = torch
        self._logger = trt.Logger(trt.Logger.ERROR)
        self._runtime = trt.Runtime(self._logger)
        self._engine = self._runtime.deserialize_cuda_engine(self.plan_path.read_bytes())
        if self._engine is None:
            raise RuntimeError(f'Failed to deserialize TensorRT plan: {self.plan_path}')
        self._context = self._engine.create_execution_context()

        # Pre-allocate max_batch GPU output buffers.
        self._out_bufs = {}
        for o in self.meta['outputs']:
            shape = tuple([self.max_batch] + [int(d) for d in o['dims'][1:]])
            self._out_bufs[o['name']] = torch.empty(shape, dtype=torch.float32, device='cuda')
        in_tail = tuple(int(d) for d in self.input_dims[1:])
        self._in_buf = torch.empty((self.max_batch, *in_tail), dtype=torch.float32, device='cuda')
        self._host_in_buf = torch.empty((self.max_batch, *in_tail), dtype=torch.float32, pin_memory=True)

    def close(self):
        """Release TensorRT execution resources and CUDA buffers."""
        self._context = None
        self._engine = None
        self._runtime = None
        self._in_buf = None
        self._host_in_buf = None
        self._out_bufs = {}
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def evaluate_planes(self, planes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Evaluate ``(N, 112, 8, 8)`` planes in batches up to ``max_batch``."""
        torch = self._torch
        n = len(planes)
        if n == 0:
            return (
                np.zeros((0, 1858), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
                None if self.mlh_name is None else np.zeros((0,), dtype=np.float32),
            )

        pol_parts, wdl_parts, mlh_parts = [], [], []
        stream = torch.cuda.current_stream().cuda_stream
        for start in range(0, n, self.max_batch):
            bs = min(self.max_batch, n - start)
            host_view = self._host_in_buf[:bs]
            host_view.numpy()[:] = planes[start:start + bs]
            in_view = self._in_buf[:bs]
            in_view.copy_(host_view, non_blocking=True)
            self._context.set_input_shape(self.input_name, tuple(in_view.shape))
            self._context.set_tensor_address(self.input_name, in_view.data_ptr())
            for name, buf in self._out_bufs.items():
                self._context.set_tensor_address(name, buf[:bs].data_ptr())
            if not self._context.execute_async_v3(stream):
                raise RuntimeError('TensorRT execute_async_v3 failed on Lc0 engine')
            torch.cuda.synchronize()

            pol = self._out_bufs[self.policy_name][:bs].cpu().numpy().copy()
            pol_parts.append(pol)
            if self.wdl_name is not None:
                wdl = self._out_bufs[self.wdl_name][:bs].cpu().numpy().copy()
                if not self.wdl_is_probs:
                    mx = np.max(wdl, axis=-1, keepdims=True)
                    ex = np.exp(np.clip(wdl - mx, -80.0, 0.0))
                    wdl = ex / np.clip(ex.sum(axis=-1, keepdims=True), 1e-12, None)
                wdl_parts.append(wdl)
            else:
                wdl_parts.append(np.full((bs, 3), 1.0 / 3.0, dtype=np.float32))
            if self.mlh_name is not None:
                mlh_parts.append(self._out_bufs[self.mlh_name][:bs, 0].cpu().numpy().copy())

        pol_all = np.concatenate(pol_parts, axis=0) if len(pol_parts) > 1 else pol_parts[0]
        wdl_all = np.concatenate(wdl_parts, axis=0) if len(wdl_parts) > 1 else wdl_parts[0]
        mlh_all = (
            (np.concatenate(mlh_parts, axis=0) if len(mlh_parts) > 1 else mlh_parts[0])
            if self.mlh_name is not None else None
        )
        return pol_all, wdl_all, mlh_all

    def evaluate_batch(
        self,
        histories: Sequence[BoardLike],
        rule50_scale: float = 1.0,
        classic_turn_plane: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        planes = np.stack([
            encode_lc0_classic_112(h, rule50_scale=rule50_scale, classic_turn_plane=classic_turn_plane)
            for h in histories
        ])
        return self.evaluate_planes(planes)

    def label_positions_with_1ply_q(
        self,
        histories: Sequence[BoardLike],
        extra_moves_per_pos: Sequence[Sequence[str]] | None = None,
        top_k_q: int = 16,
        full_action_max_legal: int = 24,
        rule50_scale: float = 1.0,
        classic_turn_plane: bool = True,
    ) -> list[dict]:
        """Run Pass-1 root Policy/WDL + batched Pass-2 1-ply child WDL for Q(s, a)."""
        if not histories:
            return []
        root_pol, root_wdl, root_mlh = self.evaluate_batch(
            histories,
            rule50_scale=rule50_scale,
            classic_turn_plane=classic_turn_plane,
        )

        results: list[dict] = []
        child_planes: list[np.ndarray] = []
        child_targets: list[tuple[int, int]] = []  # (pos_idx, legal_slot)

        for i, hist in enumerate(histories):
            last = hist[-1]
            board = last[0] if isinstance(last, tuple) else last
            legal, probs, _ = extract_legal_policy(board, root_pol[i], self.policy_is_probs)
            n_legal = len(legal)
            q_vals = np.zeros(n_legal, dtype=np.float32)
            qmask = np.zeros(n_legal, dtype=bool)

            if n_legal <= full_action_max_legal:
                cand_slots = list(range(n_legal))
            else:
                order = np.argsort(-probs)
                slot_set = set(int(x) for x in order[:top_k_q])
                if extra_moves_per_pos is not None:
                    uci_to_slot = {mv.uci(): idx for idx, mv in enumerate(legal)}
                    for uci in extra_moves_per_pos[i]:
                        if uci in uci_to_slot:
                            slot_set.add(uci_to_slot[uci])
                cand_slots = sorted(slot_set)

            # Precompute repetition counts from available history frames for accurate 1-ply terminal checks.
            hist_boards = [(item[0] if isinstance(item, tuple) else item) for item in hist[-8:]]
            key_counts = Counter(_repetition_key(hb) for hb in hist_boards)
            child_suffix = _encode_child_suffix_91(hist, not board.turn) if cand_slots else None

            for slot in cand_slots:
                mv = legal[slot]
                child = board.copy(stack=False)
                is_irrev = board.is_capture(mv) or board.piece_type_at(mv.from_square) == chess.PAWN
                child.push(mv)
                if child.is_checkmate():
                    q_vals[slot] = 1.0
                    qmask[slot] = True
                    continue
                if child.is_stalemate() or child.is_insufficient_material() or child.halfmove_clock >= 100:
                    q_vals[slot] = 0.0
                    qmask[slot] = True
                    continue
                ckey = _repetition_key(child)
                occ = 1 if is_irrev else (key_counts.get(ckey, 0) + 1)
                if occ >= 3:
                    q_vals[slot] = 0.0
                    qmask[slot] = True
                    continue

                child_planes.append(
                    _encode_child_from_suffix(
                        child,
                        occ >= 2,
                        child_suffix,
                        rule50_scale=rule50_scale,
                        classic_turn_plane=classic_turn_plane,
                    )
                )
                child_targets.append((i, slot))

            results.append(dict(
                board=board,
                legal_moves=legal,
                policy=probs,
                wdl=root_wdl[i].astype(np.float32),
                q=q_vals,
                qmask=qmask,
                full_action=False,
                mlh=float(root_mlh[i]) if root_mlh is not None else None,
            ))

        if child_planes:
            batch_arr = np.stack(child_planes, axis=0)
            _, child_wdl, _ = self.evaluate_planes(batch_arr)
            for c_idx, (pos_idx, slot) in enumerate(child_targets):
                wc, _dc, lc = child_wdl[c_idx]
                results[pos_idx]['q'][slot] = float(np.clip(lc - wc, -1.0, 1.0))
                results[pos_idx]['qmask'][slot] = True

        for r in results:
            r['full_action'] = bool(len(r['legal_moves']) > 0 and r['qmask'].all())
        return results
