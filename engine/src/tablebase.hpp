#pragma once

#include "chess_rules.hpp"
#ifdef NC_WITH_FATHOM
#include <tbprobe.h>
#endif
#include <stdexcept>

namespace nc_native {
// One instance per UCI engine. Fathom's DTZ root API is sequential.
class Tablebase {
public:
  explicit Tablebase(const std::string &path) {
    if (path.empty()) return;
#ifdef NC_WITH_FATHOM
    if (!tb_init(path.c_str()) || !TB_LARGEST) {
      tb_free();
      throw std::runtime_error("No Syzygy tables found in " + path);
    }
    enabled = true;
#else
    throw std::runtime_error("Build with NEUROCHESS_FATHOM_SOURCE to use --syzygy");
#endif
  }

  ~Tablebase() {
#ifdef NC_WITH_FATHOM
    if (enabled) tb_free();
#endif
  }
  Tablebase(const Tablebase &) = delete;
  Tablebase &operator=(const Tablebase &) = delete;

  chess::Move probe([[maybe_unused]] chess::Board &b, [[maybe_unused]] bool repeated) const {
#ifdef NC_WITH_FATHOM
    using namespace chess;
    if (!enabled || unsigned(b.occ().count()) > TB_LARGEST ||
        !b.castlingRights().isEmpty() || (repeated && b.halfMoveClock()))
      return Move::NO_MOVE;
    auto pieces = [&](PieceType type) { return b.pieces(type).getBits(); };
    const auto ep = b.enpassantSq();
    unsigned hit = tb_probe_root(
        b.us(Color::WHITE).getBits(), b.us(Color::BLACK).getBits(),
        pieces(PieceType::KING), pieces(PieceType::QUEEN), pieces(PieceType::ROOK),
        pieces(PieceType::BISHOP), pieces(PieceType::KNIGHT), pieces(PieceType::PAWN),
        b.halfMoveClock(), 0, ep == Square::NO_SQ ? 0 : ep.index(),
        b.sideToMove() == Color::WHITE, nullptr);
    if (hit == TB_RESULT_FAILED || hit == TB_RESULT_CHECKMATE || hit == TB_RESULT_STALEMATE)
      return Move::NO_MOVE;
    Movelist legal;
    movegen::legalmoves(legal, b);
    for (auto move : legal) {
      const unsigned promotion = move.typeOf() == Move::PROMOTION ? 5 - int(move.promotionType()) : 0;
      if (move.from().index() != int(TB_GET_FROM(hit)) ||
          move.to().index() != int(TB_GET_TO(hit)) || promotion != TB_GET_PROMOTES(hit))
        continue;
      // Tables have no game history. Let search handle a winning suggestion
      // that immediately gives the opponent a draw under the engine's rules.
      if (TB_GET_WDL(hit) == TB_WIN) {
        b.makeMove(move);
        Movelist replies;
        movegen::legalmoves(replies, b);
        bool draw = nc_rules::opponent_can_draw(b, replies, repeated || b.isRepetition(1));
        b.unmakeMove(move);
        if (draw) return Move::NO_MOVE;
      }
      return move;
    }
#endif
    return chess::Move::NO_MOVE;
  }
private:
  bool enabled = false;
};
} // namespace nc_native
