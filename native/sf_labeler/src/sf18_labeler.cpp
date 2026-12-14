#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <pthread.h>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

#include "bitboard.h"
#include "evaluate.h"
#include "misc.h"
#include "movegen.h"
#include "nnue/network.h"
#include "numa.h"
#include "position.h"
#include "search.h"
#include "syzygy/tbprobe.h"
#include "thread.h"
#include "tt.h"
#include "types.h"
#include "uci.h"
#include "ucioption.h"

#include "neurochess_format.hpp"

using namespace Stockfish;

namespace {

std::atomic<bool> g_sig_stop{false};

extern "C" void handle_stop_signal(int) {
    g_sig_stop.store(true, std::memory_order_relaxed);
}

struct Config {
    std::string fens_path;
    std::string pgn_stream;
    std::string out_jsonl;
    std::string out_dir;
    std::string exclude_bin;
    std::string big_net;
    std::string small_net;

    int      threads           = 16;
    size_t   hash_kb           = 1024;
    uint64_t pass1_nodes       = 60000;
    uint64_t pass2_nodes       = 20000;
    int      pass2_multipv     = 4;
    bool     clear_history     = true;
    bool     pin_cores         = false;
    size_t warmup     = 0;
    size_t shard_size = 16384;
    size_t progress_every = 2000;

    bool     early_stop               = false;
    uint64_t early_stop_min_nodes     = 18000;
    int      early_stop_stable_depths = 4;
    int      early_stop_decisive_cp   = 600;

    // PGN streaming options
    int    min_elo        = 2000;
    int    plies_per_game = 5;
    int    min_ply_gap    = 5;
    int    min_moves      = 24;
    size_t quota          = 0;  // 0 = unlimited
};

struct FenTask {
    size_t      index = 0;
    std::string fen;
    int         raw_ep = -1;
};

struct LabelResult {
    size_t                  index       = 0;
    std::string             fen;
    std::vector<nc::PvEntry> pvs;
    int                     depth       = 0;
    int                     seldepth    = 0;
    uint64_t                nodes       = 0;
    double                  elapsed_ms  = 0.0;
    bool                    valid       = false;
    int                     split_idx   = 0;
    nc::NcRecord            record{};
};

void init_worker_options(OptionsMap& opts) {
    opts.add("NumaPolicy", Option("none"));
    opts.add("Threads", Option(1, 1, 1024));
    opts.add("Hash", Option(1, 1, 33554432));
    opts.add("Ponder", Option(false));
    opts.add("MultiPV", Option(1, 1, MAX_MOVES));
    opts.add("Skill Level", Option(20, 0, 20));
    opts.add("Move Overhead", Option(10, 0, 5000));
    opts.add("nodestime", Option(0, 0, 10000));
    opts.add("UCI_Chess960", Option(false));
    opts.add("UCI_LimitStrength", Option(false));
    opts.add("UCI_Elo", Option(Search::Skill::LowestElo, Search::Skill::LowestElo, Search::Skill::HighestElo));
    opts.add("UCI_ShowWDL", Option(false));
    opts.add("SyzygyPath", Option(""));
    opts.add("SyzygyProbeDepth", Option(1, 1, 100));
    opts.add("Syzygy50MoveRule", Option(true));
    opts.add("SyzygyProbeLimit", Option(7, 0, 7));
}

bool convert_fast_slot_to_pv(const Search::FastPvSlot& slot,
                             Color                     stm,
                             nc::PvEntry&              out) {
    if (!slot.valid || slot.move == Move::none())
        return false;

    out.move     = slot.move;
    out.depth    = slot.depth;
    out.seldepth = slot.selDepth;

    if (slot.score.is<Score::Mate>()) {
        int plies = slot.score.get<Score::Mate>().plies;
        int m     = (plies > 0 ? (plies + 1) : plies) / 2;
        if (m == 0)
            return false;
        out.is_mate = true;
        out.val_stm = m;
    } else if (slot.score.is<Score::Tablebase>()) {
        auto tb     = slot.score.get<Score::Tablebase>();
        out.is_mate = false;
        out.val_stm = tb.win ? (20000 - tb.plies) : (-20000 - tb.plies);
    } else {
        out.is_mate = false;
        out.val_stm = slot.score.get<Score::InternalUnits>().value;
    }

    (void) stm;
    nc::compute_score_targets(out.is_mate, out.val_stm, out.rank, out.q, out.wdl);
    return true;
}

class BatchEngineSlot {
   public:
    BatchEngineSlot(const LazyNumaReplicatedSystemWide<Eval::NNUE::Networks>& shared_nets,
                    const Config&                                            cfg) :
        cfg_(cfg) {
        init_worker_options(options_);
        tt_.resize_kb(cfg_.hash_kb);

        Search::SearchManager::UpdateContext ctx{};
        Search::SharedState                  ss(options_, threads_, tt_, shared_hists_, shared_nets);
        threads_.set_sync_single(ss, ctx);

        Search::SearchManager* sm = threads_.main_manager();
        sm->fastPv                = &fast_pv_;
        if (cfg_.early_stop) {
            sm->earlyStopMinNodes     = cfg_.early_stop_min_nodes;
            sm->earlyStopStableDepths = cfg_.early_stop_stable_depths;
            sm->earlyStopDecisiveCp   = cfg_.early_stop_decisive_cp;
        }
    }

    bool evaluate_fen(const FenTask& task, LabelResult& out, bool emit_record) {
        out.index = task.index;
        out.fen   = task.fen;
        out.valid = false;
        out.pvs.clear();

        StateInfo   tmp_st{};
        Position    tmp_pos;
        tmp_pos.set(task.fen, false, &tmp_st);
        MoveList<LEGAL> legal(tmp_pos);
        const size_t    legal_cnt = legal.size();
        if (legal_cnt < 2 || legal_cnt > nc::MAX_MOVES)
            return false;

        const Color stm = tmp_pos.side_to_move();

        auto t0 = std::chrono::steady_clock::now();

        tt_.clear_fast();
        if (cfg_.clear_history) {
            threads_.clear();
        }

        // Disable early stop during MultiPV passes; enable only on Pass 1 if configured
        Search::SearchManager* sm = threads_.main_manager();
        auto apply_early_stop = [&](bool enable) {
            if (enable && cfg_.early_stop) {
                sm->earlyStopMinNodes     = cfg_.early_stop_min_nodes;
                sm->earlyStopStableDepths = cfg_.early_stop_stable_depths;
                sm->earlyStopDecisiveCp   = cfg_.early_stop_decisive_cp;
            } else {
                sm->earlyStopMinNodes     = 0;
                sm->earlyStopStableDepths = 0;
                sm->earlyStopDecisiveCp   = 0;
            }
        };

        std::vector<nc::PvEntry> merged;
        merged.reserve(8);
        bool     has_p1      = false;
        uint64_t total_nodes = 0;
        int      p1_depth    = 0;
        int      p1_seldepth = 0;

        auto merge_slot = [&](const nc::PvEntry& e) {
            for (auto& cur : merged) {
                if (cur.move == e.move) {
                    if (e.depth > cur.depth)
                        cur = e;
                    return;
                }
            }
            merged.push_back(e);
        };

        // Pass 1: MP1
        if (cfg_.pass1_nodes > 0) {
            options_.set_direct("MultiPV", "1");
            apply_early_stop(true);
            Search::LimitsType lim1;
            lim1.nodes     = cfg_.pass1_nodes;
            lim1.startTime = now();
            threads_.run_sync_direct(options_, task.fen, false, lim1, true);
            total_nodes += fast_pv_.nodes;
            if (fast_pv_.count > 0) {
                nc::PvEntry e;
                if (convert_fast_slot_to_pv(fast_pv_.slots[0], stm, e)) {
                    p1_depth    = e.depth;
                    p1_seldepth = e.seldepth;
                    merge_slot(e);
                    has_p1 = true;
                }
            }
        }

        // Pass 2: Warm-TT MultiPV
        if (cfg_.pass2_nodes > 0) {
            int eff_mpv = std::max(1, std::min(cfg_.pass2_multipv, static_cast<int>(legal_cnt)));
            options_.set_direct("MultiPV", std::to_string(eff_mpv));
            apply_early_stop(cfg_.pass1_nodes == 0);
            Search::LimitsType lim2;
            lim2.nodes     = cfg_.pass2_nodes;
            lim2.startTime = now();
            // Reuse TT from Pass 1 (warm TT) when Pass 1 ran
            threads_.run_sync_direct(options_, task.fen, false, lim2, cfg_.pass1_nodes == 0);
            total_nodes += fast_pv_.nodes;
            for (size_t i = 0; i < fast_pv_.count; ++i) {
                nc::PvEntry e;
                if (convert_fast_slot_to_pv(fast_pv_.slots[i], stm, e)) {
                    if (p1_depth == 0 && i == 0) {
                        p1_depth    = e.depth;
                        p1_seldepth = e.seldepth;
                    }
                    merge_slot(e);
                }
            }
        }

        auto t1        = std::chrono::steady_clock::now();
        out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out.nodes      = total_nodes;
        out.depth      = p1_depth;
        out.seldepth   = p1_seldepth;

        if (merged.empty())
            return false;

        if (has_p1 && merged.size() > 1) {
            std::stable_sort(merged.begin() + 1, merged.end(), [](const nc::PvEntry& a, const nc::PvEntry& b) {
                return a.rank > b.rank;
            });
        } else {
            std::stable_sort(merged.begin(), merged.end(), [](const nc::PvEntry& a, const nc::PvEntry& b) {
                return a.rank > b.rank;
            });
        }
        if (merged.size() > 4)
            merged.resize(4);

        out.pvs = std::move(merged);

        if (emit_record) {
            if (!nc::fill_nc_record(tmp_pos, legal, task.raw_ep, out.pvs, out.record))
                return false;
            out.split_idx = nc::split_index_for_key(out.record.key);
        }
        out.valid = true;
        return true;
    }

   private:
    const Config&                        cfg_;
    OptionsMap                           options_;
    TranspositionTable                   tt_;
    std::map<NumaIndex, SharedHistories> shared_hists_;
    ThreadPool                           threads_;
    Search::FastPvCapture                fast_pv_;
};

// ---------------- Dedup / Exclusion Keys ----------------

struct Key16 {
    uint8_t b[16];
    bool    operator==(const Key16& o) const { return std::memcmp(b, o.b, 16) == 0; }
};

struct Key16Hash {
    size_t operator()(const Key16& k) const noexcept {
        uint64_t a, c;
        std::memcpy(&a, k.b, 8);
        std::memcpy(&c, k.b + 8, 8);
        return static_cast<size_t>(a ^ (c * 0x9e3779b97f4a7c15ULL));
    }
};

class DedupTable {
   public:
    void load_sorted_exclude_bin(const std::string& path) {
        if (path.empty())
            return;
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) {
            std::cerr << "Cannot open exclude-bin: " << path << "\n";
            std::exit(1);
        }
        size_t sz = static_cast<size_t>(in.tellg());
        if (sz % 16 != 0) {
            std::cerr << "exclude-bin size not multiple of 16: " << path << "\n";
            std::exit(1);
        }
        in.seekg(0);
        excluded_.resize(sz / 16);
        in.read(reinterpret_cast<char*>(excluded_.data()), static_cast<std::streamsize>(sz));
        // Sort lexicographically in case file wasn't strictly sorted
        if (!std::is_sorted(excluded_.begin(), excluded_.end(), [](const Key16& a, const Key16& b) {
                return std::memcmp(a.b, b.b, 16) < 0;
            })) {
            std::sort(excluded_.begin(), excluded_.end(), [](const Key16& a, const Key16& b) {
                return std::memcmp(a.b, b.b, 16) < 0;
            });
        }
    }

    bool contains(const uint8_t key[16]) {
        Key16 k;
        std::memcpy(k.b, key, 16);
        if (!excluded_.empty()) {
            if (std::binary_search(excluded_.begin(), excluded_.end(), k,
                                   [](const Key16& a, const Key16& b) {
                                       return std::memcmp(a.b, b.b, 16) < 0;
                                   }))
                return true;
        }
        std::lock_guard<std::mutex> lk(mu_);
        return seen_.find(k) != seen_.end();
    }

    bool try_add(const uint8_t key[16]) {
        Key16 k;
        std::memcpy(k.b, key, 16);
        if (!excluded_.empty()) {
            if (std::binary_search(excluded_.begin(), excluded_.end(), k,
                                   [](const Key16& a, const Key16& b) {
                                       return std::memcmp(a.b, b.b, 16) < 0;
                                   }))
                return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        return seen_.insert(k).second;
    }

   private:
    std::vector<Key16>                  excluded_;
    std::mutex                          mu_;
    std::unordered_set<Key16, Key16Hash> seen_;
};

// ---------------- PGN Scanner + Fast SAN Parser ----------------

int parse_min_tc_seconds(std::string_view tc) {
    size_t plus = tc.find('+');
    if (plus == std::string_view::npos)
        return 9999;
    int base = 0, inc = 0;
    auto parse_int = [](std::string_view s, int& out) -> bool {
        if (s.empty())
            return false;
        int v = 0;
        for (char c : s) {
            if (c < '0' || c > '9')
                return false;
            v = v * 10 + (c - '0');
        }
        out = v;
        return true;
    };
    if (!parse_int(tc.substr(0, plus), base) || !parse_int(tc.substr(plus + 1), inc))
        return 9999;
    return base + 40 * inc;
}

Move parse_san_move(const Position& pos, std::string_view tok) {
    while (!tok.empty() && (tok.back() == '+' || tok.back() == '#' || tok.back() == '!' || tok.back() == '?'))
        tok.remove_suffix(1);
    if (tok.empty())
        return Move::none();

    MoveList<LEGAL> legal(pos);

    if (tok == "O-O" || tok == "0-0") {
        for (const auto& m : legal) {
            if (m.type_of() == CASTLING && m.to_sq() > m.from_sq())
                return m;
        }
        return Move::none();
    }
    if (tok == "O-O-O" || tok == "0-0-0") {
        for (const auto& m : legal) {
            if (m.type_of() == CASTLING && m.to_sq() < m.from_sq())
                return m;
        }
        return Move::none();
    }

    PieceType promo = NO_PIECE_TYPE;
    if (tok.size() >= 2 && tok[tok.size() - 2] == '=') {
        char pc = tok.back();
        if (pc == 'Q')
            promo = QUEEN;
        else if (pc == 'R')
            promo = ROOK;
        else if (pc == 'B')
            promo = BISHOP;
        else if (pc == 'N')
            promo = KNIGHT;
        else
            return Move::none();
        tok.remove_suffix(2);
    }

    if (tok.size() < 2)
        return Move::none();

    char f_ch = tok[tok.size() - 2];
    char r_ch = tok[tok.size() - 1];
    if (f_ch < 'a' || f_ch > 'h' || r_ch < '1' || r_ch > '8')
        return Move::none();
    Square to_sq = make_square(File(f_ch - 'a'), Rank(r_ch - '1'));
    tok.remove_suffix(2);

    PieceType pt = PAWN;
    if (!tok.empty()) {
        char p0 = tok[0];
        if (p0 == 'N') {
            pt = KNIGHT;
            tok.remove_prefix(1);
        } else if (p0 == 'B') {
            pt = BISHOP;
            tok.remove_prefix(1);
        } else if (p0 == 'R') {
            pt = ROOK;
            tok.remove_prefix(1);
        } else if (p0 == 'Q') {
            pt = QUEEN;
            tok.remove_prefix(1);
        } else if (p0 == 'K') {
            pt = KING;
            tok.remove_prefix(1);
        }
    }

    int from_file = -1, from_rank = -1;
    for (char c : tok) {
        if (c == 'x')
            continue;
        if (c >= 'a' && c <= 'h')
            from_file = c - 'a';
        else if (c >= '1' && c <= '8')
            from_rank = c - '1';
        else
            return Move::none();
    }

    for (const auto& m : legal) {
        if (m.type_of() == CASTLING)
            continue;
        if (m.to_sq() != to_sq)
            continue;
        if (type_of(pos.moved_piece(m)) != pt)
            continue;
        if (from_file >= 0 && int(file_of(m.from_sq())) != from_file)
            continue;
        if (from_rank >= 0 && int(rank_of(m.from_sq())) != from_rank)
            continue;
        if (promo != NO_PIECE_TYPE) {
            if (m.type_of() != PROMOTION || m.promotion_type() != promo)
                continue;
        } else if (m.type_of() == PROMOTION) {
            continue;
        }
        return m;
    }
    return Move::none();
}

void extract_fens_from_pgn_game(const std::string&    movetext,
                                const std::string&    start_fen,
                                uint64_t              game_seed,
                                int                   plies_per_game,
                                int                   min_ply_gap,
                                int                   min_moves,
                                std::vector<FenTask>& out_tasks,
                                size_t&               next_idx) {
    // Parse SAN tokens while skipping {...} comments, (...) variations, $NAG, move numbers
    std::vector<std::string_view> sans;
    sans.reserve(128);
    size_t i = 0, n = movetext.size();
    while (i < n) {
        char c = movetext[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            ++i;
            continue;
        }
        if (c == '{') {
            size_t end = movetext.find('}', i + 1);
            if (end == std::string::npos)
                break;
            i = end + 1;
            continue;
        }
        if (c == ';') {
            size_t end = movetext.find('\n', i + 1);
            if (end == std::string::npos)
                break;
            i = end + 1;
            continue;
        }
        if (c == '(') {
            int depth = 1;
            ++i;
            while (i < n && depth > 0) {
                if (movetext[i] == '(')
                    ++depth;
                else if (movetext[i] == ')')
                    --depth;
                else if (movetext[i] == '{') {
                    size_t end = movetext.find('}', i + 1);
                    if (end == std::string::npos) {
                        i = n;
                        break;
                    }
                    i = end;
                }
                ++i;
            }
            continue;
        }
        size_t j = i;
        while (j < n && movetext[j] != ' ' && movetext[j] != '\t' && movetext[j] != '\r'
               && movetext[j] != '\n' && movetext[j] != '{' && movetext[j] != '(')
            ++j;
        std::string_view tok(movetext.data() + i, j - i);
        i = j;

        if (tok.empty() || tok[0] == '$')
            continue;
        if (tok == "1-0" || tok == "0-1" || tok == "1/2-1/2" || tok == "*")
            break;
        // Skip move number like "1.", "12...", or standalone digits
        if (tok.back() == '.' || (tok[0] >= '0' && tok[0] <= '9' && tok != "0-0" && tok != "0-0-0")) {
            size_t dot = tok.find('.');
            if (dot != std::string_view::npos) {
                while (dot < tok.size() && tok[dot] == '.')
                    ++dot;
                if (dot >= tok.size())
                    continue;
                tok = tok.substr(dot);
            } else {
                continue;
            }
        }
        if (!tok.empty())
            sans.push_back(tok);
    }

    if (static_cast<int>(sans.size()) < min_moves)
        return;

    std::deque<StateInfo> sts(1);
    Position              pos;
    pos.set(start_fen, false, &sts.back());

    std::vector<Move> moves;
    moves.reserve(sans.size());
    for (auto san : sans) {
        Move m = parse_san_move(pos, san);
        if (m == Move::none())
            return;
        moves.push_back(m);
        sts.emplace_back();
        pos.do_move(m, sts.back());
    }

    int lo = 10;
    int hi = static_cast<int>(moves.size()) - 4;
    if (hi <= lo)
        return;

    int target_k = std::min(plies_per_game, std::max(1, (hi - lo) / min_ply_gap));
    std::vector<int> candidates;
    candidates.reserve(hi - lo);
    for (int p = lo; p < hi; ++p)
        candidates.push_back(p);

    std::mt19937_64 rng(game_seed);
    std::shuffle(candidates.begin(), candidates.end(), rng);

    std::vector<int> picks;
    picks.reserve(target_k);
    for (int ply : candidates) {
        bool ok = true;
        for (int p : picks) {
            if (std::abs(ply - p) < min_ply_gap) {
                ok = false;
                break;
            }
        }
        if (ok) {
            picks.push_back(ply);
            if (static_cast<int>(picks.size()) >= target_k)
                break;
        }
    }
    std::sort(picks.begin(), picks.end());

    sts.clear();
    sts.emplace_back();
    pos.set(start_fen, false, &sts.back());
    size_t pick_idx = 0;
    for (int ply = 0; ply < static_cast<int>(moves.size()) && pick_idx < picks.size(); ++ply) {
        if (ply == picks[pick_idx]) {
            MoveList<LEGAL> legal(pos);
            if (legal.size() >= 2 && legal.size() <= nc::MAX_MOVES) {
                std::string fen = pos.fen();
                int         rep = nc::parse_raw_ep_from_fen(fen);
                out_tasks.push_back(FenTask{next_idx++, std::move(fen), rep});
            }
            ++pick_idx;
        }
        sts.emplace_back();
        pos.do_move(moves[ply], sts.back());
    }
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else {
            out.push_back(c);
        }
    }
    return out;
}

void write_jsonl_result(std::ostream& os, const LabelResult& r) {
    os << "{\"index\":" << r.index
       << ",\"fen\":\"" << json_escape(r.fen) << "\""
       << ",\"depth\":" << r.depth
       << ",\"seldepth\":" << r.seldepth
       << ",\"nodes\":" << r.nodes
       << ",\"elapsed_ms\":" << std::fixed << std::setprecision(3) << r.elapsed_ms
       << ",\"pvs\":[";

    Color stm = WHITE;
    {
        size_t sp = r.fen.find(' ');
        if (sp != std::string::npos && sp + 1 < r.fen.size() && r.fen[sp + 1] == 'b')
            stm = BLACK;
    }

    for (size_t i = 0; i < r.pvs.size(); ++i) {
        const auto& pv = r.pvs[i];
        if (i > 0)
            os << ',';
        int white_val = (stm == WHITE) ? pv.val_stm : -pv.val_stm;
        os << "{\"uci\":\"" << nc::move_to_uci_std(pv.move) << "\"";
        if (pv.is_mate)
            os << ",\"mate\":" << white_val;
        else
            os << ",\"cp\":" << white_val;
        os << ",\"rank\":" << std::setprecision(1) << pv.rank
           << ",\"q\":" << std::setprecision(6) << pv.q
           << ",\"wdl\":[" << pv.wdl[0] << "," << pv.wdl[1] << "," << pv.wdl[2] << "]"
           << ",\"depth\":" << pv.depth
           << ",\"seldepth\":" << pv.seldepth
           << "}";
    }
    os << "]}\n";
}

void pin_thread_to_core(int worker_idx) {
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0)
        return;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(static_cast<unsigned>(worker_idx) % hw, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
}

Config parse_cli(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto        need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--fens")
            cfg.fens_path = need("--fens");
        else if (arg == "--pgn-stream")
            cfg.pgn_stream = need("--pgn-stream");
        else if (arg == "--out-jsonl")
            cfg.out_jsonl = need("--out-jsonl");
        else if (arg == "--out-dir")
            cfg.out_dir = need("--out-dir");
        else if (arg == "--exclude-bin")
            cfg.exclude_bin = need("--exclude-bin");
        else if (arg == "--big-net")
            cfg.big_net = need("--big-net");
        else if (arg == "--small-net")
            cfg.small_net = need("--small-net");
        else if (arg == "--threads")
            cfg.threads = std::max(1, std::stoi(need("--threads")));
        else if (arg == "--hash-kb")
            cfg.hash_kb = std::max<size_t>(64, std::stoull(need("--hash-kb")));
        else if (arg == "--pass1-nodes")
            cfg.pass1_nodes = std::stoull(need("--pass1-nodes"));
        else if (arg == "--pass2-nodes")
            cfg.pass2_nodes = std::stoull(need("--pass2-nodes"));
        else if (arg == "--pass2-multipv")
            cfg.pass2_multipv = std::max(1, std::stoi(need("--pass2-multipv")));
        else if (arg == "--clear-history")
            cfg.clear_history = true;
        else if (arg == "--no-clear-history")
            cfg.clear_history = false;
        else if (arg == "--pin-cores")
            cfg.pin_cores = true;
        else if (arg == "--warmup")
            cfg.warmup = std::stoull(need("--warmup"));
        else if (arg == "--shard-size")
            cfg.shard_size = std::max<size_t>(1, std::stoull(need("--shard-size")));
        else if (arg == "--early-stop")
            cfg.early_stop = true;
        else if (arg == "--early-stop-min-nodes")
            cfg.early_stop_min_nodes = std::stoull(need("--early-stop-min-nodes"));
        else if (arg == "--early-stop-stable-depths")
            cfg.early_stop_stable_depths = std::stoi(need("--early-stop-stable-depths"));
        else if (arg == "--early-stop-decisive-cp")
            cfg.early_stop_decisive_cp = std::stoi(need("--early-stop-decisive-cp"));
        else if (arg == "--min-elo")
            cfg.min_elo = std::stoi(need("--min-elo"));
        else if (arg == "--plies-per-game")
            cfg.plies_per_game = std::max(1, std::stoi(need("--plies-per-game")));
        else if (arg == "--min-ply-gap")
            cfg.min_ply_gap = std::max(1, std::stoi(need("--min-ply-gap")));
        else if (arg == "--min-moves")
            cfg.min_moves = std::max(16, std::stoi(need("--min-moves")));
        else if (arg == "--quota")
            cfg.quota = std::stoull(need("--quota"));
        else if (arg == "--progress-every")
            cfg.progress_every = std::stoull(need("--progress-every"));
        else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: sf18_labeler (--fens PATH | --pgn-stream PATH|-) "
                         "[--out-jsonl PATH] [--out-dir DIR] [--threads N] [--hash-kb K] "
                         "[--pass1-nodes N1] [--pass2-nodes N2] [--pass2-multipv M] "
                         "[--clear-history|--no-clear-history] [--early-stop] [--pin-cores] "
                         "[--warmup N] [--quota N] [--progress-every N]\n";
            std::exit(0);
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            std::exit(2);
        }
    }
    if (cfg.fens_path.empty() && cfg.pgn_stream.empty()) {
        std::cerr << "Must specify --fens or --pgn-stream\n";
        std::exit(2);
    }
    return cfg;
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_stop_signal);
    std::signal(SIGTERM, handle_stop_signal);
    Config cfg = parse_cli(argc, argv);

    Bitboards::init();
    Position::init();

    // Must outlive networks!
    NumaReplicationContext numa_ctx(NumaConfig{});
    std::string            bin_dir = CommandLine::get_binary_directory(argv[0]);

    LazyNumaReplicatedSystemWide<Eval::NNUE::Networks> shared_nets(
        numa_ctx,
        std::make_unique<Eval::NNUE::Networks>(
            Eval::NNUE::EvalFile{EvalFileDefaultNameBig, "None", ""},
            Eval::NNUE::EvalFile{EvalFileDefaultNameSmall, "None", ""}));

    shared_nets.modify_and_replicate([&](Eval::NNUE::Networks& nets) {
        nets.big.load(bin_dir, cfg.big_net.empty() ? std::string(EvalFileDefaultNameBig) : cfg.big_net);
        nets.small.load(bin_dir, cfg.small_net.empty() ? std::string(EvalFileDefaultNameSmall) : cfg.small_net);
    });

    DedupTable dedup;
    if (!cfg.exclude_bin.empty())
        dedup.load_sorted_exclude_bin(cfg.exclude_bin);

    bool emit_record = !cfg.out_dir.empty();
    bool emit_jsonl  = !cfg.out_jsonl.empty();

    std::unique_ptr<nc::NpyShardWriter> shard_writer;
    if (emit_record)
        shard_writer = std::make_unique<nc::NpyShardWriter>(cfg.out_dir, cfg.shard_size);

    std::unique_ptr<std::ofstream> jsonl_out;
    if (emit_jsonl) {
        std::filesystem::create_directories(std::filesystem::path(cfg.out_jsonl).parent_path());
        jsonl_out = std::make_unique<std::ofstream>(cfg.out_jsonl, std::ios::binary | std::ios::trunc);
    }

    if (!cfg.fens_path.empty()) {
        std::vector<FenTask> tasks;
        {
            std::ifstream in(cfg.fens_path);
            if (!in) {
                std::cerr << "Failed to open FEN file: " << cfg.fens_path << "\n";
                return 1;
            }
            std::string line;
            size_t      idx = 0;
            while (std::getline(in, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == ' '))
                    line.pop_back();
                if (line.empty())
                    continue;
                int rep = nc::parse_raw_ep_from_fen(line);
                tasks.push_back(FenTask{idx++, std::move(line), rep});
            }
        }

        const size_t total_tasks = tasks.size();
        if (total_tasks == 0) {
            std::cerr << "No FENs loaded.\n";
            return 1;
        }

        // Pre-construct worker slots sequentially so OptionsMap init is deterministic
        std::vector<std::unique_ptr<BatchEngineSlot>> slots;
        slots.reserve(cfg.threads);
        for (int w = 0; w < cfg.threads; ++w)
            slots.push_back(std::make_unique<BatchEngineSlot>(shared_nets, cfg));

        // Optional thermal/TT/cache warmup on first N positions (not recorded in output)
        if (cfg.warmup > 0) {
            std::atomic<size_t> w_cursor{0};
            const size_t        w_limit = std::min(cfg.warmup, total_tasks);
            std::vector<std::thread> w_threads;
            for (int t = 0; t < cfg.threads; ++t) {
                w_threads.emplace_back([&, t]() {
                    if (cfg.pin_cores)
                        pin_thread_to_core(t);
                    LabelResult dummy;
                    while (true) {
                        size_t i = w_cursor.fetch_add(1, std::memory_order_relaxed);
                        if (i >= w_limit)
                            break;
                        slots[t]->evaluate_fen(tasks[i], dummy, false);
                    }
                });
            }
            for (auto& th : w_threads)
                th.join();
        }

        std::vector<LabelResult> results(emit_jsonl ? total_tasks : 0);
        std::atomic<size_t>      cursor{0};
        std::atomic<uint64_t>    total_nodes{0};
        std::atomic<size_t>      valid_count{0};
        std::mutex               writer_mu;

        auto t_start = std::chrono::steady_clock::now();

        std::vector<std::thread> workers;
        workers.reserve(cfg.threads);
        for (int t = 0; t < cfg.threads; ++t) {
            workers.emplace_back([&, t]() {
                if (cfg.pin_cores)
                    pin_thread_to_core(t);

                std::vector<LabelResult> local_batch;
                local_batch.reserve(16);

                while (true) {
                    const size_t start = cursor.fetch_add(4, std::memory_order_relaxed);
                    if (start >= total_tasks)
                        break;
                    const size_t end = std::min(start + 4, total_tasks);
                    for (size_t i = start; i < end; ++i) {
                        LabelResult res;
                        bool        ok = slots[t]->evaluate_fen(tasks[i], res, emit_record);
                        total_nodes.fetch_add(res.nodes, std::memory_order_relaxed);
                        if (ok) {
                            valid_count.fetch_add(1, std::memory_order_relaxed);
                            if (emit_jsonl)
                                results[i] = res;
                            if (emit_record) {
                                if (cfg.exclude_bin.empty() || dedup.try_add(res.record.key))
                                    local_batch.push_back(std::move(res));
                            }
                        }
                    }
                    if (emit_record && local_batch.size() >= 16) {
                        std::lock_guard<std::mutex> lk(writer_mu);
                        for (const auto& item : local_batch)
                            shard_writer->add(item.split_idx, item.record);
                        local_batch.clear();
                    }
                }
                if (emit_record && !local_batch.empty()) {
                    std::lock_guard<std::mutex> lk(writer_mu);
                    for (const auto& item : local_batch)
                        shard_writer->add(item.split_idx, item.record);
                }
            });
        }
        for (auto& th : workers)
            th.join();

        auto   t_end     = std::chrono::steady_clock::now();
        double elapsed_s = std::chrono::duration<double>(t_end - t_start).count();

        if (emit_jsonl) {
            for (const auto& r : results) {
                if (r.valid)
                    write_jsonl_result(*jsonl_out, r);
            }
            jsonl_out->flush();
        }
        if (emit_record)
            shard_writer->close("{\"source\":\"sf18_labeler\"}");

        size_t vc = valid_count.load();
        std::fprintf(stderr,
                     "[sf18_labeler] threads=%d hash_kb=%zu pos=%zu/%zu elapsed=%.3fs "
                     "rate=%.2f pos/s nps=%.2f Mnps\n",
                     cfg.threads, cfg.hash_kb, vc, total_tasks, elapsed_s,
                     vc / std::max(1e-6, elapsed_s),
                     total_nodes.load() / std::max(1e-6, elapsed_s) / 1e6);
        return 0;
    }

    // Streaming PGN mode (--pgn-stream)
    std::ifstream pgn_file;
    std::istream* pgn_in = &std::cin;
    if (cfg.pgn_stream != "-") {
        pgn_file.open(cfg.pgn_stream);
        if (!pgn_file) {
            std::cerr << "Failed to open PGN stream: " << cfg.pgn_stream << "\n";
            return 1;
        }
        pgn_in = &pgn_file;
    }

    std::vector<std::unique_ptr<BatchEngineSlot>> slots;
    slots.reserve(cfg.threads);
    for (int w = 0; w < cfg.threads; ++w)
        slots.push_back(std::make_unique<BatchEngineSlot>(shared_nets, cfg));

    std::mutex              q_mu;
    std::condition_variable q_cv;
    std::deque<FenTask>     task_queue;
    bool                  eof_reached = false;
    std::atomic<bool>     stop_flag{false};
    std::atomic<size_t>   added_count{0};
    std::atomic<size_t>   deduped_count{0};
    std::atomic<uint64_t> games_seen{0};
    std::atomic<uint64_t> total_nodes{0};
    std::mutex            writer_mu;
    size_t                written_count = 0;

    auto t_start = std::chrono::steady_clock::now();

    std::thread producer([&]() {
        constexpr char StartFEN[] = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        std::string    line;
        size_t         next_idx  = 0;
        uint64_t       game_num  = 0;

        while (!stop_flag.load(std::memory_order_relaxed) && !g_sig_stop.load(std::memory_order_relaxed)) {
            int         w_elo = 0, b_elo = 0;
            std::string tc, fen = StartFEN, variant;
            bool        saw_header = false;

            while (!stop_flag.load(std::memory_order_relaxed) && !g_sig_stop.load(std::memory_order_relaxed) &&
                   std::getline(*pgn_in, line)) {
                if (!line.empty() && line.back() == '\r')
                    line.pop_back();
                if (line.empty()) {
                    if (saw_header)
                        break;
                    continue;
                }
                if (line[0] == '[') {
                    saw_header = true;
                    if (line.rfind("[WhiteElo \"", 0) == 0) {
                        size_t q = line.find('"', 11);
                        if (q != std::string::npos && q > 11) {
                            int  v = 0;
                            bool ok = true;
                            for (size_t k = 11; k < q; ++k) {
                                if (line[k] < '0' || line[k] > '9') {
                                    ok = false;
                                    break;
                                }
                                v = v * 10 + (line[k] - '0');
                            }
                            w_elo = ok ? v : -1;
                        } else {
                            w_elo = -1;
                        }
                    } else if (line.rfind("[BlackElo \"", 0) == 0) {
                        size_t q = line.find('"', 11);
                        if (q != std::string::npos && q > 11) {
                            int  v = 0;
                            bool ok = true;
                            for (size_t k = 11; k < q; ++k) {
                                if (line[k] < '0' || line[k] > '9') {
                                    ok = false;
                                    break;
                                }
                                v = v * 10 + (line[k] - '0');
                            }
                            b_elo = ok ? v : -1;
                        } else {
                            b_elo = -1;
                        }
                    } else if (line.rfind("[TimeControl \"", 0) == 0) {
                        size_t q = line.find('"', 14);
                        if (q != std::string::npos)
                            tc = line.substr(14, q - 14);
                    } else if (line.rfind("[FEN \"", 0) == 0) {
                        size_t q = line.find('"', 6);
                        if (q != std::string::npos)
                            fen = line.substr(6, q - 6);
                    } else if (line.rfind("[Variant \"", 0) == 0) {
                        size_t q = line.find('"', 10);
                        if (q != std::string::npos)
                            variant = line.substr(10, q - 10);
                    }
                } else {
                    break;
                }
            }
            if (!saw_header || stop_flag.load(std::memory_order_relaxed) || g_sig_stop.load(std::memory_order_relaxed))
                break;

            ++game_num;
            games_seen.store(game_num, std::memory_order_relaxed);
            bool keep = (w_elo >= 0 && b_elo >= 0 && std::min(w_elo, b_elo) >= cfg.min_elo
                         && parse_min_tc_seconds(tc) >= 180
                         && (variant.empty() || variant == "Standard"));

            std::string movetext;
            if (!line.empty() && line[0] != '[') {
                movetext = line;
                movetext.push_back('\n');
            }
            while (!stop_flag.load(std::memory_order_relaxed) && !g_sig_stop.load(std::memory_order_relaxed) &&
                   std::getline(*pgn_in, line)) {
                if (!line.empty() && line.back() == '\r')
                    line.pop_back();
                if (line.empty())
                    break;
                if (keep) {
                    movetext.append(line);
                    movetext.push_back('\n');
                }
            }

            if (!keep || movetext.empty() || stop_flag.load(std::memory_order_relaxed) || g_sig_stop.load(std::memory_order_relaxed))
                continue;

            std::vector<FenTask> extracted;
            extract_fens_from_pgn_game(movetext, fen, game_num * 0x9e3779b97f4a7c15ULL,
                                       cfg.plies_per_game, cfg.min_ply_gap, cfg.min_moves,
                                       extracted, next_idx);
            if (extracted.empty())
                continue;

            while (!stop_flag.load(std::memory_order_relaxed) && !g_sig_stop.load(std::memory_order_relaxed)) {
                {
                    std::lock_guard<std::mutex> lk(q_mu);
                    if (task_queue.size() < 4096) {
                        for (auto& ft : extracted)
                            task_queue.push_back(std::move(ft));
                        q_cv.notify_all();
                        break;
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        {
            std::lock_guard<std::mutex> lk(q_mu);
            eof_reached = true;
        }
        q_cv.notify_all();
    });

    std::vector<std::thread> workers;
    workers.reserve(cfg.threads);
    for (int t = 0; t < cfg.threads; ++t) {
        workers.emplace_back([&, t]() {
            if (cfg.pin_cores)
                pin_thread_to_core(t);
            while (!stop_flag.load(std::memory_order_relaxed) && !g_sig_stop.load(std::memory_order_relaxed)) {
                std::vector<FenTask> batch;
                {
                    std::unique_lock<std::mutex> lk(q_mu);
                    q_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                        return !task_queue.empty() || eof_reached ||
                               stop_flag.load(std::memory_order_relaxed) ||
                               g_sig_stop.load(std::memory_order_relaxed);
                    });
                    while (!task_queue.empty() && batch.size() < 4) {
                        batch.push_back(std::move(task_queue.front()));
                        task_queue.pop_front();
                    }
                    if (batch.empty() && (eof_reached || stop_flag.load(std::memory_order_relaxed) || g_sig_stop.load(std::memory_order_relaxed)))
                        break;
                }
                if (batch.empty())
                    continue;
                for (const auto& ft : batch) {
                    if (stop_flag.load(std::memory_order_relaxed) || g_sig_stop.load(std::memory_order_relaxed))
                        break;
                    if (cfg.quota > 0 && added_count.load(std::memory_order_relaxed) >= cfg.quota) {
                        stop_flag.store(true, std::memory_order_relaxed);
                        q_cv.notify_all();
                        break;
                    }
                    if (emit_record) {
                        StateInfo tmp_st{};
                        Position  tmp_pos;
                        tmp_pos.set(ft.fen, false, &tmp_st);
                        MoveList<LEGAL> legal(tmp_pos);
                        if (legal.size() < 2 || legal.size() > nc::MAX_MOVES)
                            continue;
                        bool has_legal_ep = false;
                        for (const auto& m : legal) {
                            if (m.type_of() == Stockfish::EN_PASSANT) {
                                has_legal_ep = true;
                                break;
                            }
                        }
                        uint8_t pre_key[16];
                        nc::compute_position_key(tmp_pos, has_legal_ep, pre_key);
                        if (dedup.contains(pre_key)) {
                            deduped_count.fetch_add(1, std::memory_order_relaxed);
                            continue;
                        }
                    }

                    LabelResult res;
                    bool        ok = slots[t]->evaluate_fen(ft, res, emit_record);
                    total_nodes.fetch_add(res.nodes, std::memory_order_relaxed);
                    if (!ok)
                        continue;

                    std::lock_guard<std::mutex> lk(writer_mu);
                    if (cfg.quota > 0 && written_count >= cfg.quota) {
                        stop_flag.store(true, std::memory_order_relaxed);
                        q_cv.notify_all();
                        break;
                    }
                    if (emit_record && !dedup.try_add(res.record.key)) {
                        deduped_count.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    ++written_count;
                    added_count.store(written_count, std::memory_order_relaxed);
                    if (emit_record)
                        shard_writer->add(res.split_idx, res.record);
                    if (emit_jsonl)
                        write_jsonl_result(*jsonl_out, res);
                    if (cfg.progress_every > 0 &&
                        (written_count % cfg.progress_every == 0 || (cfg.quota > 0 && written_count == cfg.quota))) {
                        auto   now_tp = std::chrono::steady_clock::now();
                        double el_s   = std::chrono::duration<double>(now_tp - t_start).count();
                        std::fprintf(stderr,
                                     "[progress] added=%zu quota=%zu rate=%.2f pos/s nps=%.2f Mnps deduped=%zu games=%llu\n",
                                     written_count, cfg.quota,
                                     written_count / std::max(1e-3, el_s),
                                     total_nodes.load(std::memory_order_relaxed) / std::max(1e-3, el_s) / 1e6,
                                     deduped_count.load(std::memory_order_relaxed),
                                     static_cast<unsigned long long>(games_seen.load(std::memory_order_relaxed)));
                        std::fflush(stderr);
                    }
                    if (cfg.quota > 0 && written_count >= cfg.quota) {
                        stop_flag.store(true, std::memory_order_relaxed);
                        q_cv.notify_all();
                        break;
                    }
                }
            }
        });
    }

    for (auto& th : workers)
        th.join();
    stop_flag.store(true, std::memory_order_relaxed);

    auto   t_end     = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t_end - t_start).count();

    if (emit_jsonl)
        jsonl_out->flush();
    if (emit_record)
        shard_writer->close("{\"source\":\"lichess_games_native\"}");

    size_t ac = written_count;
    std::fprintf(stderr,
                 "[sf18_labeler:pgn] threads=%d hash_kb=%zu added=%zu elapsed=%.3fs "
                 "rate=%.2f pos/s nps=%.2f Mnps deduped=%zu games=%llu\n",
                 cfg.threads, cfg.hash_kb, ac, elapsed_s,
                 ac / std::max(1e-6, elapsed_s),
                 total_nodes.load() / std::max(1e-6, elapsed_s) / 1e6,
                 deduped_count.load(),
                 static_cast<unsigned long long>(games_seen.load()));
    std::fflush(stderr);
    if (cfg.pgn_stream == "-" && (stop_flag.load() || g_sig_stop.load()))
        std::_Exit(0);
    producer.join();
    return 0;
}
