// High-throughput C++ position feeder & 1-ply child plane encoder for BT6 Mistake-Book distillation.
// Compiles to a shared library (libbt6_feeder.so) called from Python via ctypes with zero-copy NumPy buffers.
//
// Build:
//   g++ -O3 -std=c++20 -shared -fPIC -march=native -Iengine/third_party/chess-library -Iengine/src \
//       native/bt6_feeder/bt6_feeder.cpp -o libbt6_feeder.so

#include "chess.hpp"
#include "chess_rules.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Bit-exact BLAKE2b-128 (matches hashlib.blake2b(..., digest_size=16))
// ---------------------------------------------------------------------------
inline uint64_t rotr64(uint64_t x, unsigned n) {
    return (x >> n) | (x << (64u - n));
}

inline void blake2b_compress(uint64_t h[8], const uint8_t block[128], uint64_t t0, uint64_t t1, bool last) {
    static constexpr uint64_t IV[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
        0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
    };
    static constexpr uint8_t SIGMA[12][16] = {
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
        {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
        {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
        {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
        {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
        {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
        {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
        {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
        {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
        {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
        {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    };

    uint64_t m[16];
    std::memcpy(m, block, 128);

    uint64_t v[16];
    for (int i = 0; i < 8; ++i) {
        v[i] = h[i];
        v[i + 8] = IV[i];
    }
    v[12] ^= t0;
    v[13] ^= t1;
    if (last) v[14] = ~v[14];

    auto G = [&](int r, int i, int a, int b, int c, int d) {
        v[a] = v[a] + v[b] + m[SIGMA[r][2 * i]];
        v[d] = rotr64(v[d] ^ v[a], 32);
        v[c] = v[c] + v[d];
        v[b] = rotr64(v[b] ^ v[c], 24);
        v[a] = v[a] + v[b] + m[SIGMA[r][2 * i + 1]];
        v[d] = rotr64(v[d] ^ v[a], 16);
        v[c] = v[c] + v[d];
        v[b] = rotr64(v[b] ^ v[c], 63);
    };

    for (int r = 0; r < 12; ++r) {
        G(r, 0, 0, 4, 8, 12);
        G(r, 1, 1, 5, 9, 13);
        G(r, 2, 2, 6, 10, 14);
        G(r, 3, 3, 7, 11, 15);
        G(r, 4, 0, 5, 10, 15);
        G(r, 5, 1, 6, 11, 12);
        G(r, 6, 2, 7, 8, 13);
        G(r, 7, 3, 4, 9, 14);
    }

    for (int i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
}

inline void blake2b_128(const void* data, size_t len, uint8_t out[16]) {
    uint64_t h[8] = {
        0x6a09e667f3bcc908ULL ^ 0x01010010ULL,
        0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL,
        0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL,
        0x9b05688c2b3e6c1fULL,
        0x1f83d9abfb41bd6bULL,
        0x5be0cd19137e2179ULL,
    };
    const uint8_t* ptr = static_cast<const uint8_t*>(data);
    uint64_t t0 = 0;
    size_t off = 0;
    while (len - off > 128) {
        t0 += 128;
        blake2b_compress(h, ptr + off, t0, 0, false);
        off += 128;
    }
    uint8_t last[128] = {};
    size_t rem = len - off;
    if (rem > 0) std::memcpy(last, ptr + off, rem);
    t0 += rem;
    blake2b_compress(h, last, t0, 0, true);
    std::memcpy(out, h, 16);
}

// ---------------------------------------------------------------------------
// Fast open-addressed 128-bit key set (0 = empty slot sentinel)
// ---------------------------------------------------------------------------
struct Key128 {
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool empty() const noexcept { return lo == 0 && hi == 0; }
    bool operator==(const Key128& o) const noexcept { return lo == o.lo && hi == o.hi; }
};

class KeySet {
   public:
    explicit KeySet(size_t initial_pow2 = 1u << 20) {
        table_.resize(initial_pow2);
        mask_ = initial_pow2 - 1;
    }

    bool insert(const uint8_t key[16]) {
        Key128 k;
        std::memcpy(&k.lo, key, 8);
        std::memcpy(&k.hi, key + 8, 8);
        if (k.empty()) k.lo = 1;  // astronomically unlikely sentinel guard
        if ((size_ + 1) * 10 >= table_.size() * 7) {
            rehash(table_.size() * 2);
        }
        size_t idx = mix(k.lo ^ (k.hi * 0x9e3779b97f4a7c15ULL)) & mask_;
        while (true) {
            const Key128& cur = table_[idx];
            if (cur.empty()) {
                table_[idx] = k;
                ++size_;
                return true;
            }
            if (cur == k) return false;
            idx = (idx + 1) & mask_;
        }
    }

    bool contains(const uint8_t key[16]) const {
        Key128 k;
        std::memcpy(&k.lo, key, 8);
        std::memcpy(&k.hi, key + 8, 8);
        if (k.empty()) k.lo = 1;
        size_t idx = mix(k.lo ^ (k.hi * 0x9e3779b97f4a7c15ULL)) & mask_;
        while (true) {
            const Key128& cur = table_[idx];
            if (cur.empty()) return false;
            if (cur == k) return true;
            idx = (idx + 1) & mask_;
        }
    }

    size_t size() const noexcept { return size_; }

   private:
    static inline uint64_t mix(uint64_t x) noexcept {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }

    void rehash(size_t new_cap) {
        std::vector<Key128> nt(new_cap);
        size_t nm = new_cap - 1;
        for (const auto& k : table_) {
            if (k.empty()) continue;
            size_t idx = mix(k.lo ^ (k.hi * 0x9e3779b97f4a7c15ULL)) & nm;
            while (!nt[idx].empty()) idx = (idx + 1) & nm;
            nt[idx] = k;
        }
        table_.swap(nt);
        mask_ = nm;
    }

    std::vector<Key128> table_;
    size_t mask_ = 0;
    size_t size_ = 0;
};

// ---------------------------------------------------------------------------
// Canonical position key matching neurochess.encoding.position_key bit-for-bit
// ---------------------------------------------------------------------------
inline void compute_canonical_key(const chess::Board& board, const chess::Movelist& legal, uint8_t out[16]) {
    static constexpr char PieceChars[12] = {'P', 'N', 'B', 'R', 'Q', 'K', 'p', 'n', 'b', 'r', 'q', 'k'};
    char buf[128];
    size_t p = 0;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            auto pc = board.at(chess::Square(r * 8 + f));
            if (pc == chess::Piece::NONE) {
                ++empty;
            } else {
                if (empty > 0) {
                    buf[p++] = static_cast<char>('0' + empty);
                    empty = 0;
                }
                int idx = static_cast<int>(pc.type()) + (pc.color() == chess::Color::WHITE ? 0 : 6);
                buf[p++] = PieceChars[idx];
            }
        }
        if (empty > 0) buf[p++] = static_cast<char>('0' + empty);
        if (r > 0) buf[p++] = '/';
    }

    buf[p++] = ' ';
    buf[p++] = (board.sideToMove() == chess::Color::WHITE) ? 'w' : 'b';
    buf[p++] = ' ';

    using Side = chess::Board::CastlingRights::Side;
    auto cr = board.castlingRights();
    size_t cstart = p;
    if (cr.has(chess::Color::WHITE, Side::KING_SIDE)) buf[p++] = 'K';
    if (cr.has(chess::Color::WHITE, Side::QUEEN_SIDE)) buf[p++] = 'Q';
    if (cr.has(chess::Color::BLACK, Side::KING_SIDE)) buf[p++] = 'k';
    if (cr.has(chess::Color::BLACK, Side::QUEEN_SIDE)) buf[p++] = 'q';
    if (p == cstart) buf[p++] = '-';

    buf[p++] = ' ';
    bool has_legal_ep = false;
    for (const auto& m : legal) {
        if (m.typeOf() == chess::Move::ENPASSANT) {
            has_legal_ep = true;
            break;
        }
    }
    auto ep = board.enpassantSq();
    if (has_legal_ep && ep != chess::Square::NO_SQ) {
        int idx = ep.index();
        buf[p++] = static_cast<char>('a' + (idx & 7));
        buf[p++] = static_cast<char>('1' + (idx >> 3));
    } else {
        buf[p++] = '-';
    }

    blake2b_128(buf, p, out);
}

// ---------------------------------------------------------------------------
// Compact 8-ply board history & Lc0 classical 112-plane encoder
// ---------------------------------------------------------------------------
struct BoardFrame {
    uint64_t bb[12] = {};  // 0..5 = White P,N,B,R,Q,K; 6..11 = Black P,N,B,R,Q,K
    uint64_t rep_hash = 0; // Repetition key (Zobrist hash ignoring halfmove/fullmove)
    bool rep2 = false;
};

inline BoardFrame capture_frame(const chess::Board& b, bool rep2) {
    BoardFrame f;
    using PT = chess::PieceType;
    static constexpr PT PTs[6] = {PT::PAWN, PT::KNIGHT, PT::BISHOP, PT::ROOK, PT::QUEEN, PT::KING};
    for (int pt = 0; pt < 6; ++pt) {
        f.bb[pt] = b.pieces(PTs[pt], chess::Color::WHITE).getBits();
        f.bb[6 + pt] = b.pieces(PTs[pt], chess::Color::BLACK).getBits();
    }
    f.rep_hash = b.hash();
    f.rep2 = rep2;
    return f;
}

inline void write_frame_to_planes(const BoardFrame& f, chess::Color us, int base_plane, float* planes) {
    const int flip = (us == chess::Color::WHITE) ? 0 : 56;
    const int us_off = (us == chess::Color::WHITE) ? 0 : 6;
    const int th_off = 6 - us_off;
    for (int pt = 0; pt < 6; ++pt) {
        uint64_t ubb = f.bb[us_off + pt];
        float* up = planes + (base_plane + pt) * 64;
        while (ubb) {
            int sq = __builtin_ctzll(ubb);
            ubb &= ubb - 1;
            up[sq ^ flip] = 1.0f;
        }
        uint64_t tbb = f.bb[th_off + pt];
        float* tp = planes + (base_plane + 6 + pt) * 64;
        while (tbb) {
            int sq = __builtin_ctzll(tbb);
            tbb &= tbb - 1;
            tp[sq ^ flip] = 1.0f;
        }
    }
    if (f.rep2) {
        std::fill_n(planes + (base_plane + 12) * 64, 64, 1.0f);
    }
}

inline void fill_lc0_meta_planes(const chess::Board& b, float rule50_scale, float* planes) {
    using Side = chess::Board::CastlingRights::Side;
    auto cr = b.castlingRights();
    auto us = b.sideToMove();
    auto them = ~us;
    if (cr.has(us, Side::QUEEN_SIDE)) std::fill_n(planes + 104 * 64, 64, 1.0f);
    if (cr.has(us, Side::KING_SIDE)) std::fill_n(planes + 105 * 64, 64, 1.0f);
    if (cr.has(them, Side::QUEEN_SIDE)) std::fill_n(planes + 106 * 64, 64, 1.0f);
    if (cr.has(them, Side::KING_SIDE)) std::fill_n(planes + 107 * 64, 64, 1.0f);
    if (us == chess::Color::BLACK) std::fill_n(planes + 108 * 64, 64, 1.0f);
    float r50 = static_cast<float>(std::min<uint32_t>(b.halfMoveClock(), 99u)) / rule50_scale;
    if (r50 != 0.0f) std::fill_n(planes + 109 * 64, 64, r50);
    // plane 110 stays 0.0f
    std::fill_n(planes + 111 * 64, 64, 1.0f);
}

inline void encode_lc0_112(const chess::Board& cur, const BoardFrame* frames, int n_frames, float rule50_scale, float* planes) {
    std::memset(planes, 0, 112 * 64 * sizeof(float));
    const chess::Color us = cur.sideToMove();
    const BoardFrame& oldest = frames[0];
    for (int offset = 0; offset < 8; ++offset) {
        if (offset < n_frames) {
            write_frame_to_planes(frames[n_frames - 1 - offset], us, offset * 13, planes);
        } else {
            BoardFrame pad = oldest;
            pad.rep2 = false;
            write_frame_to_planes(pad, us, offset * 13, planes);
        }
    }
    fill_lc0_meta_planes(cur, rule50_scale, planes);
}

// ---------------------------------------------------------------------------
// Stored CandidateState for zero-decode Pass-2 1-ply child expansion
// ---------------------------------------------------------------------------
struct CandidateState {
    chess::Board board;
    chess::Movelist moves;
    std::array<BoardFrame, 8> frames{};
    int n_frames = 0;
    std::vector<uint64_t> rep_hashes;  // reversible-window hashes up to current position (inclusive)
};

// ---------------------------------------------------------------------------
// Buffered line / stream reader supporting plain files and zstd pipes
// ---------------------------------------------------------------------------
class StreamReader {
   public:
    ~StreamReader() { close(); }

    bool open(const std::string& path) {
        close();
        bool is_zst = path.size() >= 4 && path.compare(path.size() - 4, 4, ".zst") == 0;
        bool is_zst_partial = path.size() >= 12 && path.compare(path.size() - 12, 12, ".zst.partial") == 0;
        if (is_zst || is_zst_partial) {
            std::string cmd = "zstd -dc --force -- \"" + path + "\" 2>/dev/null";
            fp_ = popen(cmd.c_str(), "r");
            is_pipe_ = true;
        } else if (path.rfind("cmd:", 0) == 0) {
            fp_ = popen(path.c_str() + 4, "r");
            is_pipe_ = true;
        } else {
            fp_ = std::fopen(path.c_str(), "rb");
            is_pipe_ = false;
        }
        if (!fp_) return false;
        buf_.resize(4 * 1024 * 1024);
        std::setvbuf(fp_, buf_.data(), _IOFBF, buf_.size());
        return true;
    }

    void close() {
        if (fp_) {
            if (is_pipe_) pclose(fp_);
            else std::fclose(fp_);
            fp_ = nullptr;
        }
    }

    bool readline(std::string& out) {
        out.clear();
        if (!fp_) return false;
        char chunk[4096];
        bool got_any = false;
        while (std::fgets(chunk, sizeof(chunk), fp_) != nullptr) {
            got_any = true;
            size_t len = std::strlen(chunk);
            out.append(chunk, len);
            if (len > 0 && chunk[len - 1] == '\n') break;
        }
        while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
        return got_any;
    }

    bool is_open() const noexcept { return fp_ != nullptr; }

   private:
    FILE* fp_ = nullptr;
    bool is_pipe_ = false;
    std::vector<char> buf_;
};

// ---------------------------------------------------------------------------
// Fast deterministic PRNG (xoshiro256++ / splitmix64)
// ---------------------------------------------------------------------------
struct Rng {
    uint64_t state = 0x9e3779b97f4a7c15ULL;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

// ---------------------------------------------------------------------------
// Main Feeder class
// ---------------------------------------------------------------------------
class Bt6Feeder {
   public:
    explicit Bt6Feeder(uint64_t seed) : rng_(seed) {}

    size_t load_exclude_keys_file(const char* path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) return 0;
        uint8_t key[16];
        size_t added = 0;
        while (in.read(reinterpret_cast<char*>(key), 16)) {
            if (seen_.insert(key)) ++added;
        }
        return added;
    }

    size_t load_exclude_fens_file(const char* path) {
        std::ifstream in(path);
        if (!in) return 0;
        std::string line;
        size_t added = 0;
        while (std::getline(in, line)) {
            while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) line.pop_back();
            size_t s = 0;
            while (s < line.size() && std::isspace(static_cast<unsigned char>(line[s]))) ++s;
            if (s >= line.size() || line[s] == '#') continue;
            try {
                chess::Board b(line.substr(s));
                chess::Movelist legal;
                chess::movegen::legalmoves(legal, b);
                uint8_t key[16];
                compute_canonical_key(b, legal, key);
                if (seen_.insert(key)) ++added;
            } catch (...) {
            }
        }
        return added;
    }

    bool open_source(int source_type, const char* path, int min_elo, int min_ply, int max_ply,
                     int stride, int min_time_sec, int min_puzzle_rating, int sample_puzzle_ply2,
                     float rule50_scale) {
        source_type_ = source_type;
        min_elo_ = min_elo;
        min_ply_ = min_ply;
        max_ply_ = max_ply;
        stride_ = std::max(1, stride);
        min_time_sec_ = min_time_sec;
        min_puzzle_rating_ = min_puzzle_rating;
        sample_puzzle_ply2_ = sample_puzzle_ply2 != 0;
        rule50_scale_ = rule50_scale > 0.0f ? rule50_scale : 1.0f;
        pending_.clear();
        pending_cursor_ = 0;
        pgn_header_line_.clear();
        has_carry_header_ = false;
        return reader_.open(path);
    }

    int next_batch(int batch_slot, int max_count, uint8_t* out_tokens, float* out_meta, int16_t* out_moves,
                   int16_t* out_n_legal, uint8_t* out_keys, float* out_lc0_planes, int32_t* out_info) {
        auto& states = batch_states_[batch_slot & 1];
        states.clear();
        states.reserve(max_count);
        int emitted = 0;

        while (emitted < max_count) {
            if (pending_cursor_ >= pending_.size()) {
                pending_.clear();
                pending_cursor_ = 0;
                if (!fill_pending()) break;
                if (pending_.empty()) continue;
            }
            PendingCandidate& pc = pending_[pending_cursor_++];
            if (pc.state.moves.size() < 2 || pc.state.moves.size() > 256) continue;
            ++stats_candidates_raw_;

            uint8_t key[16];
            compute_canonical_key(pc.state.board, pc.state.moves, key);
            if (!seen_.insert(key)) {
                ++stats_dedup_skipped_;
                continue;
            }

            // Write NeuroChess history-free inputs matching neurochess.records.empty_record
            uint8_t* tok = out_tokens + static_cast<size_t>(emitted) * 64;
            float* meta = out_meta + static_cast<size_t>(emitted) * 12;
            nc_rules::encode(pc.state.board, pc.raw_ep, tok, meta);
            meta[5] = 0.0f;
            meta[6] = 0.0f;
            meta[7] = 0.0f;
            meta[10] = 0.0f;

            int16_t* mvs = out_moves + static_cast<size_t>(emitted) * 256;
            std::fill_n(mvs, 256, static_cast<int16_t>(-1));
            const int n_legal = static_cast<int>(pc.state.moves.size());
            const chess::Color side = pc.state.board.sideToMove();
            for (int j = 0; j < n_legal; ++j) {
                mvs[j] = static_cast<int16_t>(nc_rules::action(pc.state.moves[j], side));
            }
            out_n_legal[emitted] = static_cast<int16_t>(n_legal);
            std::memcpy(out_keys + static_cast<size_t>(emitted) * 16, key, 16);

            // Encode Lc0 112 planes WITH REAL HISTORY for BT6
            float* pl = out_lc0_planes + static_cast<size_t>(emitted) * 112 * 64;
            encode_lc0_112(pc.state.board, pc.state.frames.data(), pc.state.n_frames, rule50_scale_, pl);

            if (out_info) {
                int piece_count = static_cast<int>(pc.state.board.occ().count());
                out_info[emitted * 4 + 0] = source_type_;
                out_info[emitted * 4 + 1] = pc.ply;
                out_info[emitted * 4 + 2] = piece_count;
                out_info[emitted * 4 + 3] = pc.rating;
            }

            states.push_back(std::move(pc.state));
            ++emitted;
            ++stats_emitted_;
        }
        return emitted;
    }

    int expand_children(int batch_slot, int num_requests, const int32_t* req_cand_idx, const int16_t* req_move_slot,
                        float* out_child_planes, int32_t* out_nn_req_idx, float* out_terminal_q,
                        uint8_t* out_is_terminal) {
        const auto& states = batch_states_[batch_slot & 1];
        int nn_count = 0;
        chess::Movelist replies;

        for (int r = 0; r < num_requests; ++r) {
            int ci = req_cand_idx[r];
            int slot = req_move_slot[r];
            if (ci < 0 || ci >= static_cast<int>(states.size())) {
                out_is_terminal[r] = 1;
                out_terminal_q[r] = 0.0f;
                continue;
            }
            const CandidateState& cand = states[ci];
            if (slot < 0 || slot >= static_cast<int>(cand.moves.size())) {
                out_is_terminal[r] = 1;
                out_terminal_q[r] = 0.0f;
                continue;
            }
            const chess::Move mv = cand.moves[slot];
            bool is_irrev = (cand.board.at(mv.from()).type() == chess::PieceType::PAWN) || cand.board.isCapture(mv);

            chess::Board child = cand.board;
            child.makeMove(mv);

            replies.clear();
            chess::movegen::legalmoves(replies, child);
            if (replies.empty()) {
                out_is_terminal[r] = 1;
                out_terminal_q[r] = child.inCheck() ? 1.0f : 0.0f;
                continue;
            }
            if (nc_rules::insufficient(child) || child.halfMoveClock() >= 100) {
                out_is_terminal[r] = 1;
                out_terminal_q[r] = 0.0f;
                continue;
            }

            uint64_t chash = child.hash();
            int occ = 1;
            if (!is_irrev) {
                for (uint64_t h : cand.rep_hashes) {
                    if (h == chash) ++occ;
                }
            }
            if (occ >= 3) {
                out_is_terminal[r] = 1;
                out_terminal_q[r] = 0.0f;
                continue;
            }

            // Build child's 8-frame history by shifting parent's trailing <=7 frames + child frame
            out_is_terminal[r] = 0;
            BoardFrame cframes[8];
            int keep = std::min(cand.n_frames, 7);
            int pstart = cand.n_frames - keep;
            for (int k = 0; k < keep; ++k) cframes[k] = cand.frames[pstart + k];
            cframes[keep] = capture_frame(child, occ >= 2);
            encode_lc0_112(child, cframes, keep + 1, rule50_scale_,
                           out_child_planes + static_cast<size_t>(nn_count) * 112 * 64);
            out_nn_req_idx[nn_count] = r;
            ++nn_count;
        }
        return nn_count;
    }

    void get_stats(uint64_t out[6]) const {
        out[0] = stats_items_read_;
        out[1] = stats_items_accepted_;
        out[2] = stats_candidates_raw_;
        out[3] = stats_dedup_skipped_;
        out[4] = stats_emitted_;
        out[5] = seen_.size();
    }

   private:
    struct PendingCandidate {
        CandidateState state;
        int raw_ep = -1;
        int ply = 0;
        int rating = 0;
    };

    bool fill_pending() {
        if (!reader_.is_open()) return false;
        if (source_type_ == 0) return read_next_pgn_game();
        if (source_type_ == 1) return read_next_puzzle_line();
        if (source_type_ == 2) return read_next_eval_line();
        if (source_type_ == 3) return read_next_fen_line();
        return false;
    }

    // ---- Source 0: Lichess PGN ----
    static bool parse_tag(const std::string& line, std::string_view& key, std::string_view& val) {
        if (line.size() < 5 || line[0] != '[') return false;
        size_t sp = line.find(' ');
        if (sp == std::string::npos) return false;
        size_t q1 = line.find('"', sp);
        if (q1 == std::string::npos) return false;
        size_t q2 = line.rfind('"');
        if (q2 == std::string::npos || q2 <= q1) return false;
        key = std::string_view(line.data() + 1, sp - 1);
        val = std::string_view(line.data() + q1 + 1, q2 - q1 - 1);
        return true;
    }

    static int parse_int_sv(std::string_view sv) {
        int v = 0;
        bool any = false;
        for (char c : sv) {
            if (c >= '0' && c <= '9') {
                v = v * 10 + (c - '0');
                any = true;
            } else {
                break;
            }
        }
        return any ? v : -1;
    }

    bool read_next_pgn_game() {
        std::string line;
        int white_elo = -1, black_elo = -1, base_time = 999999;
        bool variant_ok = true;
        bool has_fen_tag = false;
        std::string start_fen;
        bool saw_tags = false;
        std::string movetext;

        while (true) {
            if (has_carry_header_) {
                line.swap(pgn_header_line_);
                has_carry_header_ = false;
            } else {
                if (!reader_.readline(line)) {
                    if (!saw_tags && movetext.empty()) return false;
                    break;
                }
            }
            if (line.empty()) continue;
            if (line[0] == '[') {
                if (!movetext.empty()) {
                    pgn_header_line_.swap(line);
                    has_carry_header_ = true;
                    break;
                }
                saw_tags = true;
                std::string_view k, v;
                if (parse_tag(line, k, v)) {
                    if (k == "WhiteElo") white_elo = parse_int_sv(v);
                    else if (k == "BlackElo") black_elo = parse_int_sv(v);
                    else if (k == "Variant") {
                        if (v != "Standard" && v != "From Position") variant_ok = false;
                    } else if (k == "FEN") {
                        has_fen_tag = true;
                        start_fen.assign(v);
                    } else if (k == "TimeControl") {
                        if (v == "-") base_time = 999999;
                        else {
                            int bt = parse_int_sv(v);
                            int inc = 0;
                            size_t plus = v.find('+');
                            if (plus != std::string_view::npos) inc = std::max(0, parse_int_sv(v.substr(plus + 1)));
                            base_time = (bt >= 0) ? (bt + 40 * inc) : 0;
                        }
                    }
                }
            } else {
                if (!movetext.empty()) movetext.push_back(' ');
                movetext.append(line);
            }
        }

        ++stats_items_read_;
        if (!variant_ok || has_fen_tag) return true;
        if (white_elo < min_elo_ || black_elo < min_elo_) return true;
        if (base_time < min_time_sec_) return true;
        if (movetext.empty()) return true;

        // Parse SAN tokens stripping {comments}, (variations), move numbers, NAGs
        std::vector<std::string_view> sans;
        sans.reserve(160);
        int brace = 0, paren = 0;
        const size_t n = movetext.size();
        size_t i = 0;
        while (i < n) {
            char c = movetext[i];
            if (c == '{') { ++brace; ++i; continue; }
            if (c == '}') { if (brace > 0) --brace; ++i; continue; }
            if (brace > 0) { ++i; continue; }
            if (c == '(') { ++paren; ++i; continue; }
            if (c == ')') { if (paren > 0) --paren; ++i; continue; }
            if (paren > 0) { ++i; continue; }
            if (std::isspace(static_cast<unsigned char>(c))) { ++i; continue; }
            size_t start = i;
            while (i < n && !std::isspace(static_cast<unsigned char>(movetext[i])) &&
                   movetext[i] != '{' && movetext[i] != '(' && movetext[i] != ')' && movetext[i] != '}') {
                ++i;
            }
            std::string_view tok(movetext.data() + start, i - start);
            if (tok.empty()) continue;
            // Strip leading move number like "12.Nf3" or "12...Nf6"
            if (std::isdigit(static_cast<unsigned char>(tok[0]))) {
                size_t dot = tok.rfind('.');
                if (dot == std::string_view::npos) continue;  // result "1-0", "0-1", "1/2-1/2"
                tok.remove_prefix(dot + 1);
                if (tok.empty()) continue;
            }
            if (tok[0] == '$' || tok == "*" || tok == "1-0" || tok == "0-1" || tok == "1/2-1/2") continue;
            // Strip trailing annotation symbols ! ?
            while (!tok.empty() && (tok.back() == '!' || tok.back() == '?')) tok.remove_suffix(1);
            if (!tok.empty()) sans.push_back(tok);
        }

        if (static_cast<int>(sans.size()) < min_ply_ + 4) return true;
        ++stats_items_accepted_;

        chess::Board board;
        std::vector<BoardFrame> hist;
        hist.reserve(sans.size() + 1);
        std::vector<uint64_t> rep_hashes;
        rep_hashes.reserve(128);
        rep_hashes.push_back(board.hash());
        hist.push_back(capture_frame(board, false));

        const int offset = static_cast<int>(rng_.next() % static_cast<uint64_t>(stride_));
        const int avg_elo = (white_elo + black_elo) / 2;
        chess::Movelist legal;
        int raw_ep = -1;

        for (size_t ply = 0; ply < sans.size(); ++ply) {
            if (static_cast<int>(ply) > max_ply_) break;
            legal.clear();
            chess::movegen::legalmoves(legal, board);
            if (legal.empty()) break;

            // Emit current position before pushing move[ply]
            if (static_cast<int>(ply) >= min_ply_ &&
                (static_cast<int>(ply) % stride_ == offset) &&
                legal.size() >= 2 &&
                !nc_rules::insufficient(board) &&
                board.halfMoveClock() < 100) {
                PendingCandidate pc;
                pc.state.board = board;
                pc.state.moves = legal;
                int nf = static_cast<int>(std::min<size_t>(hist.size(), 8));
                for (int k = 0; k < nf; ++k) pc.state.frames[k] = hist[hist.size() - nf + k];
                pc.state.n_frames = nf;
                pc.state.rep_hashes = rep_hashes;
                pc.raw_ep = raw_ep;
                pc.ply = static_cast<int>(ply);
                pc.rating = avg_elo;
                pending_.push_back(std::move(pc));
            }

            chess::Move mv = chess::Move::NO_MOVE;
            try {
                mv = chess::uci::parseSan(board, sans[ply], legal);
            } catch (...) {
                break;
            }
            if (mv == chess::Move::NO_MOVE) break;

            bool is_irrev = (board.at(mv.from()).type() == chess::PieceType::PAWN) || board.isCapture(mv);
            raw_ep = nc_rules::nextEp(board, mv);
            board.makeMove(mv);
            if (is_irrev) rep_hashes.clear();
            uint64_t h = board.hash();
            int occ = 1;
            for (uint64_t prev_h : rep_hashes) {
                if (prev_h == h) ++occ;
            }
            rep_hashes.push_back(h);
            hist.push_back(capture_frame(board, occ >= 2));
        }
        return true;
    }

    // ---- Source 1: Lichess Puzzles CSV ----
    // PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl,OpeningTags
    bool read_next_puzzle_line() {
        std::string line;
        if (!reader_.readline(line)) return false;
        ++stats_items_read_;
        if (line.empty() || line.rfind("PuzzleId,", 0) == 0) return true;

        size_t c1 = line.find(',');
        if (c1 == std::string::npos) return true;
        size_t c2 = line.find(',', c1 + 1);
        if (c2 == std::string::npos) return true;
        size_t c3 = line.find(',', c2 + 1);
        if (c3 == std::string::npos) return true;
        size_t c4 = line.find(',', c3 + 1);
        if (c4 == std::string::npos) return true;

        std::string fen = line.substr(c1 + 1, c2 - c1 - 1);
        std::string moves_str = line.substr(c2 + 1, c3 - c2 - 1);
        int rating = parse_int_sv(std::string_view(line.data() + c3 + 1, c4 - c3 - 1));
        if (rating < min_puzzle_rating_) return true;

        std::vector<std::string_view> ucis;
        size_t i = 0;
        while (i < moves_str.size()) {
            while (i < moves_str.size() && moves_str[i] == ' ') ++i;
            size_t s = i;
            while (i < moves_str.size() && moves_str[i] != ' ') ++i;
            if (i > s) ucis.emplace_back(moves_str.data() + s, i - s);
        }
        if (ucis.size() < 2) return true;

        try {
            chess::Board board(fen);
            std::vector<BoardFrame> hist;
            std::vector<uint64_t> rep_hashes;
            rep_hashes.push_back(board.hash());
            hist.push_back(capture_frame(board, false));

            auto push_uci = [&](std::string_view u, int& raw_ep_out) -> bool {
                chess::Move mv = chess::uci::uciToMove(board, std::string(u));
                if (mv == chess::Move::NO_MOVE) return false;
                bool is_irrev = (board.at(mv.from()).type() == chess::PieceType::PAWN) || board.isCapture(mv);
                raw_ep_out = nc_rules::nextEp(board, mv);
                board.makeMove(mv);
                if (is_irrev) rep_hashes.clear();
                uint64_t h = board.hash();
                int occ = 1;
                for (uint64_t ph : rep_hashes) if (ph == h) ++occ;
                rep_hashes.push_back(h);
                hist.push_back(capture_frame(board, occ >= 2));
                return true;
            };

            auto emit_now = [&](int raw_ep, int ply_idx) {
                chess::Movelist legal;
                chess::movegen::legalmoves(legal, board);
                if (legal.size() < 2 || nc_rules::insufficient(board)) return;
                PendingCandidate pc;
                pc.state.board = board;
                pc.state.moves = legal;
                int nf = static_cast<int>(std::min<size_t>(hist.size(), 8));
                for (int k = 0; k < nf; ++k) pc.state.frames[k] = hist[hist.size() - nf + k];
                pc.state.n_frames = nf;
                pc.state.rep_hashes = rep_hashes;
                pc.raw_ep = raw_ep;
                pc.ply = ply_idx;
                pc.rating = rating;
                pending_.push_back(std::move(pc));
            };

            int raw_ep = -1;
            if (!push_uci(ucis[0], raw_ep)) return true;
            ++stats_items_accepted_;
            emit_now(raw_ep, static_cast<int>(board.fullMoveNumber() * 2));

            // Optionally also emit 2nd tactical decision in multi-move puzzles (after solver move + opponent reply)
            if (sample_puzzle_ply2_ && ucis.size() >= 4) {
                if (push_uci(ucis[1], raw_ep) && push_uci(ucis[2], raw_ep)) {
                    emit_now(raw_ep, static_cast<int>(board.fullMoveNumber() * 2));
                }
            }
        } catch (...) {
        }
        return true;
    }

    // ---- Source 2: Lichess Eval JSONL ----
    bool read_next_eval_line() {
        std::string line;
        if (!reader_.readline(line)) return false;
        ++stats_items_read_;
        size_t pos = line.find("\"fen\":\"");
        if (pos == std::string::npos) return true;
        pos += 7;
        size_t end = line.find('"', pos);
        if (end == std::string::npos) return true;
        std::string fen = line.substr(pos, end - pos);
        // Append default clocks if Lichess eval FEN only has 4 fields
        int spaces = 0;
        for (char c : fen) if (c == ' ') ++spaces;
        if (spaces == 3) fen += " 0 1";
        emit_single_fen(fen, 0);
        return true;
    }

    // ---- Source 3: Plain FEN lines ----
    bool read_next_fen_line() {
        std::string line;
        if (!reader_.readline(line)) return false;
        ++stats_items_read_;
        size_t s = 0;
        while (s < line.size() && std::isspace(static_cast<unsigned char>(line[s]))) ++s;
        if (s >= line.size() || line[s] == '#') return true;
        emit_single_fen(line.substr(s), 0);
        return true;
    }

    void emit_single_fen(const std::string& fen, int rating) {
        try {
            int raw_ep = nc_rules::rawEp(fen);
            chess::Board board(fen);
            chess::Movelist legal;
            chess::movegen::legalmoves(legal, board);
            if (legal.size() < 2 || nc_rules::insufficient(board) || board.halfMoveClock() >= 100) return;
            ++stats_items_accepted_;
            PendingCandidate pc;
            pc.state.board = board;
            pc.state.moves = legal;
            pc.state.frames[0] = capture_frame(board, false);
            pc.state.n_frames = 1;
            pc.state.rep_hashes.push_back(board.hash());
            pc.raw_ep = raw_ep;
            pc.ply = static_cast<int>(board.fullMoveNumber() * 2);
            pc.rating = rating;
            pending_.push_back(std::move(pc));
        } catch (...) {
        }
    }

    StreamReader reader_;
    KeySet seen_;
    Rng rng_;
    int source_type_ = 0;
    int min_elo_ = 2000;
    int min_ply_ = 10;
    int max_ply_ = 160;
    int stride_ = 3;
    int min_time_sec_ = 180;
    int min_puzzle_rating_ = 1400;
    bool sample_puzzle_ply2_ = true;
    float rule50_scale_ = 1.0f;

    std::string pgn_header_line_;
    bool has_carry_header_ = false;
    std::vector<PendingCandidate> pending_;
    size_t pending_cursor_ = 0;
    std::array<std::vector<CandidateState>, 2> batch_states_;

    uint64_t stats_items_read_ = 0;
    uint64_t stats_items_accepted_ = 0;
    uint64_t stats_candidates_raw_ = 0;
    uint64_t stats_dedup_skipped_ = 0;
    uint64_t stats_emitted_ = 0;
};

}  // namespace

extern "C" {

void* feeder_create(uint64_t seed) {
    return new Bt6Feeder(seed);
}

void feeder_destroy(void* handle) {
    delete static_cast<Bt6Feeder*>(handle);
}

size_t feeder_load_exclude_keys_file(void* handle, const char* path) {
    return static_cast<Bt6Feeder*>(handle)->load_exclude_keys_file(path);
}

size_t feeder_load_exclude_fens_file(void* handle, const char* path) {
    return static_cast<Bt6Feeder*>(handle)->load_exclude_fens_file(path);
}

int feeder_open_source(void* handle, int source_type, const char* path, int min_elo, int min_ply,
                       int max_ply, int stride, int min_time_sec, int min_puzzle_rating,
                       int sample_puzzle_ply2, float rule50_scale) {
    return static_cast<Bt6Feeder*>(handle)->open_source(
        source_type, path, min_elo, min_ply, max_ply, stride, min_time_sec, min_puzzle_rating,
        sample_puzzle_ply2, rule50_scale) ? 1 : 0;
}

int feeder_next_batch(void* handle, int batch_slot, int max_count, uint8_t* out_tokens, float* out_meta,
                      int16_t* out_moves, int16_t* out_n_legal, uint8_t* out_keys,
                      float* out_lc0_planes, int32_t* out_info) {
    return static_cast<Bt6Feeder*>(handle)->next_batch(
        batch_slot, max_count, out_tokens, out_meta, out_moves, out_n_legal, out_keys, out_lc0_planes, out_info);
}

int feeder_expand_children(void* handle, int batch_slot, int num_requests, const int32_t* req_cand_idx,
                           const int16_t* req_move_slot, float* out_child_planes,
                           int32_t* out_nn_req_idx, float* out_terminal_q, uint8_t* out_is_terminal) {
    return static_cast<Bt6Feeder*>(handle)->expand_children(
        batch_slot, num_requests, req_cand_idx, req_move_slot, out_child_planes, out_nn_req_idx,
        out_terminal_q, out_is_terminal);
}

void feeder_get_stats(void* handle, uint64_t* out_stats) {
    static_cast<Bt6Feeder*>(handle)->get_stats(out_stats);
}

}  // extern "C"
