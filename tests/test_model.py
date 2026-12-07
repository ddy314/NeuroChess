import chess
import numpy as np
import pytest
import torch

from neurochess import ModelConfig, NeuroChessModel, QHeadConfig, load_model
from neurochess.encoding import MAX_MOVES, encode_inputs, move_id


def tiny_model():
    torch.manual_seed(0)
    return NeuroChessModel(ModelConfig(width=32, layers=2, heads=4, head_width=16, history_free=True),
                           QHeadConfig(width=8, bins=8)).eval()


def test_encoding_is_side_to_move_relative():
    white = chess.Board()
    black = chess.Board()
    black.push_uci('e2e4')
    black = chess.Board(black.fen().replace(' b ', ' w ', 1)).mirror()  # black to move, mirrored
    t_white, *_ = encode_inputs(white)
    t_black, *_ = encode_inputs(black)
    assert t_white[0] == chess.ROOK and t_white[63] == chess.ROOK + 6
    assert t_black[0] == chess.ROOK  # own rook on a1 in the side-to-move frame


def test_move_ids_are_unique_and_padded():
    board = chess.Board('r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1')
    tokens, meta, moves, legal = encode_inputs(board)
    ids = moves[:len(legal)]
    assert tokens.shape == (64,) and meta.shape == (12,) and moves.shape == (MAX_MOVES,)
    assert len(set(ids.tolist())) == len(legal)
    assert (moves[len(legal):] == -1).all()
    assert ids.tolist() == [move_id(m, board.turn) for m in legal]


def test_forward_shapes_and_masking():
    model = tiny_model()
    tokens, meta, moves, legal = encode_inputs(chess.Board())
    batch = [torch.as_tensor(np.stack([x, x])) for x in (tokens, meta, moves)]
    policy, q, wdl = model(*batch)
    assert policy.shape == q.shape == (2, MAX_MOVES) and wdl.shape == (2, 3)
    n = len(legal)
    assert (policy[:, n:] <= -1e8).all() and (q[:, n:] == 0).all()
    assert q[:, :n].abs().max() <= 1


def test_checkpoint_round_trip(tmp_path):
    model = tiny_model()
    path = tmp_path / 'tiny.pt'
    torch.save(model.checkpoint(), path)
    loaded = load_model(path)
    inputs = [torch.as_tensor(x[None]) for x in encode_inputs(chess.Board())[:3]]
    for a, b in zip(model(*inputs), loaded(*inputs)):
        assert torch.equal(a, b)


def test_structured_ffn_export_keeps_heads_and_finite_outputs():
    from neurochess.ffn_pruning import prune_ffn

    model = tiny_model()
    row = encode_inputs(chess.Board())
    batch = tuple(np.stack([x, x]) for x in row[:3])
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.to(torch.bfloat16)
    head = model.value[0].weight.detach().clone()
    prune_ffn(model, batch, torch.device('cpu'), 96)
    assert all(block.ff[0].out_features == block.ff[2].in_features == 96 for block in model.blocks)
    assert torch.equal(head, model.value[0].weight)
    with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
        policy, q, wdl = model(*(torch.as_tensor(x) for x in batch))
    assert policy.shape == q.shape == (2, 256)
    assert wdl.shape == (2, 3)
    assert all(torch.isfinite(v).all() for v in (policy, q, wdl))


def test_load_model_use_ema_preserves_buffers(tmp_path):
    model = tiny_model()
    ckpt = model.checkpoint()
    ckpt['ema'] = {
        k: (v + 1.0 if torch.is_floating_point(v) else v.clone())
        for k, v in model.named_parameters()
    }
    path = tmp_path / 'with_ema.pt'
    torch.save(ckpt, path)

    loaded_ema = load_model(path, use_ema=True)
    assert torch.equal(loaded_ema.q_head.centers, model.q_head.centers)
    for name, param in loaded_ema.named_parameters():
        orig = dict(model.named_parameters())[name]
        if torch.is_floating_point(orig):
            assert torch.allclose(param, orig + 1.0)

    no_ema_path = tmp_path / 'no_ema.pt'
    torch.save(model.checkpoint(), no_ema_path)
    with pytest.raises(ValueError, match='EMA'):
        load_model(no_ema_path, use_ema=True)
