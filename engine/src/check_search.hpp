#pragma once
#include "chess_rules.hpp"

namespace nc_rules {
// Attacker searches checks. Defender may play ANY legal reply. Budget or depth
// exhaustion leaves the line unknown. Only a complete mating tree is accepted.
inline Move checking_mate(Board &b, bool repeated, int turns, int &budget) {
  if (!turns || budget <= 0) return Move::NO_MOVE;
  --budget;
  Movelist attacks;
  movegen::legalmoves(attacks, b);
  if (terminal(b, attacks, repeated) != Unknown) return Move::NO_MOVE;
  for (auto attack : attacks) {
    if (budget <= 0) break;
    if (b.givesCheck(attack) == CheckType::NO_CHECK) continue;
    --budget;
    b.makeMove(attack);
    Movelist replies;
    movegen::legalmoves(replies, b);
    const bool seen = repeated || b.isRepetition(1);
    const int outcome = terminal(b, replies, seen);
    bool wins = outcome == -1;
    if (outcome == Unknown && turns > 1) {
      wins = true;
      for (auto defense : replies) {
        b.makeMove(defense);
        Move next = checking_mate(b, seen || b.isRepetition(1), turns - 1, budget);
        b.unmakeMove(defense);
        if (next == Move::NO_MOVE) {
          wins = false;
          break;
        }
      }
    }
    b.unmakeMove(attack);
    if (wins) return attack;
  }
  return Move::NO_MOVE;
}
} // namespace nc_rules
