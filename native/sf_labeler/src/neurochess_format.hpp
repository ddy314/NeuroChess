#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#if defined(__F16C__)
#include <immintrin.h>
#endif

#include "movegen.h"
#include "position.h"
#include "types.h"

namespace nc {

constexpr size_t MAX_MOVES = 256;
constexpr size_t META_SIZE = 12;

#pragma pack(push, 1)
struct NcRecord {
    uint8_t  tokens[64];
    float    meta[META_SIZE];
    int16_t  moves[MAX_MOVES];
    uint16_t policy[MAX_MOVES];
    uint16_t q[MAX_MOVES];
    uint8_t  qmask[MAX_MOVES];
    float    value[3];
    float    value_weight;
    uint8_t  key[16];
    uint8_t  flags;
};
#pragma pack(pop)

static_assert(sizeof(NcRecord) == 1937, "NcRecord must match neurochess.records.DTYPE (1937 bytes)");
static_assert(offsetof(NcRecord, tokens) == 0);
static_assert(offsetof(NcRecord, meta) == 64);
static_assert(offsetof(NcRecord, moves) == 112);
static_assert(offsetof(NcRecord, policy) == 624);
static_assert(offsetof(NcRecord, q) == 1136);
static_assert(offsetof(NcRecord, qmask) == 1648);
static_assert(offsetof(NcRecord, value) == 1904);
static_assert(offsetof(NcRecord, value_weight) == 1916);
static_assert(offsetof(NcRecord, key) == 1920);
static_assert(offsetof(NcRecord, flags) == 1936);

inline uint16_t float_to_fp16(float value) {
#if defined(__F16C__)
    return static_cast<uint16_t>(_cvtss_sh(value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
    uint32_t bits;
    std::memcpy(&bits, &value, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant == 0)
            return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
    }
    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31)
        return static_cast<uint16_t>(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10)
            return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t sticky = mant & (round_bit - 1u);
        uint32_t res = mant >> shift;
        if ((mant & round_bit) && (sticky || (res & 1u)))
            res++;
        return static_cast<uint16_t>(sign | res);
    }
    uint32_t res = static_cast<uint32_t>(new_exp) << 10;
    uint32_t m_hi = mant >> 13;
    uint32_t m_lo = mant & 0x1FFFu;
    res |= m_hi;
    if (m_lo > 0x1000u || (m_lo == 0x1000u && (m_hi & 1u)))
        res++;
    return static_cast<uint16_t>(sign | res);
#endif
}

namespace detail {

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
        v[i]     = h[i];
        v[i + 8] = IV[i];
    }
    v[12] ^= t0;
    v[13] ^= t1;
    if (last)
        v[14] = ~v[14];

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

    for (int i = 0; i < 8; ++i)
        h[i] ^= v[i] ^ v[i + 8];
}

}  // namespace detail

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
    uint64_t       t0  = 0;
    size_t         off = 0;
    while (len - off > 128) {
        t0 += 128;
        detail::blake2b_compress(h, ptr + off, t0, 0, false);
        off += 128;
    }

    uint8_t last[128] = {};
    size_t  rem       = len - off;
    if (rem > 0)
        std::memcpy(last, ptr + off, rem);
    t0 += rem;
    detail::blake2b_compress(h, last, t0, 0, true);
    std::memcpy(out, h, 16);
}

inline int split_index_for_key(const uint8_t key[16]) {
    uint64_t lo;
    std::memcpy(&lo, key, 8);
    uint64_t bucket = lo % 100ULL;
    if (bucket == 0)
        return 1;  // val
    if (bucket == 1)
        return 2;  // test
    return 0;      // train
}

inline int sf16_wins(int cp, int ply = 32) {
    double m = std::min(240, std::max(ply, 0)) / 64.0;
    double a = (((0.38036525 * m - 2.82015070) * m + 23.17882135) * m) + 307.36768407;
    double b = (((-2.29434733 * m + 13.27689788) * m - 14.26828904) * m) + 63.45318330;
    double x = std::min(4000.0, std::max(static_cast<double>(cp) * 328.0 / 100.0, -4000.0));
    return static_cast<int>(0.5 + 1000.0 / (1.0 + std::exp((a - x) / b)));
}

struct PvEntry {
    Stockfish::Move move = Stockfish::Move::none();
    bool            is_mate = false;
    int             val_stm = 0;   // mate moves (non-zero) or cp from side-to-move POV
    int             depth   = 0;
    int             seldepth = 0;
    double          rank    = 0.0;
    float           q       = 0.0f;
    float           wdl[3]  = {0.0f, 0.0f, 0.0f};
};

inline void compute_score_targets(bool is_mate, int val_stm, double& rank, float& q, float wdl[3]) {
    if (is_mate) {
        if (val_stm > 0) {
            wdl[0] = 1.0f;
            wdl[1] = 0.0f;
            wdl[2] = 0.0f;
        } else {
            wdl[0] = 0.0f;
            wdl[1] = 0.0f;
            wdl[2] = 1.0f;
        }
        double sign = val_stm > 0 ? 1.0 : -1.0;
        rank        = sign * static_cast<double>(100000 - std::min(std::abs(val_stm), 10000));
    } else {
        int wins   = sf16_wins(val_stm, 32);
        int losses = sf16_wins(-val_stm, 32);
        int draws  = 1000 - wins - losses;
        wdl[0]     = static_cast<float>(wins) / 1000.0f;
        wdl[1]     = static_cast<float>(draws) / 1000.0f;
        wdl[2]     = static_cast<float>(losses) / 1000.0f;
        rank       = static_cast<double>(std::clamp(val_stm, -50000, 50000));
    }
    q = wdl[0] - wdl[2];
}

inline int parse_raw_ep_from_fen(std::string_view fen) {
    size_t i = 0, n = fen.size();
    for (int tok = 0; tok < 3; ++tok) {
        while (i < n && fen[i] == ' ')
            ++i;
        while (i < n && fen[i] != ' ')
            ++i;
    }
    while (i < n && fen[i] == ' ')
        ++i;
    if (i + 1 < n && fen[i] >= 'a' && fen[i] <= 'h' && fen[i + 1] >= '1' && fen[i + 1] <= '8') {
        size_t next = i + 2;
        if (next == n || fen[next] == ' ')
            return (fen[i + 1] - '1') * 8 + (fen[i] - 'a');
    }
    return -1;
}

inline size_t build_canonical_fen(const Stockfish::Position& pos, bool has_legal_ep, char* buf) {
    static constexpr char PieceChar[] = " PNBRQK  pnbrqk";
    size_t p = 0;
    for (int r = Stockfish::RANK_8; r >= Stockfish::RANK_1; --r) {
        int empty = 0;
        for (int f = Stockfish::FILE_A; f <= Stockfish::FILE_H; ++f) {
            Stockfish::Square sq = Stockfish::make_square(Stockfish::File(f), Stockfish::Rank(r));
            Stockfish::Piece  pc = pos.piece_on(sq);
            if (pc == Stockfish::NO_PIECE) {
                ++empty;
            } else {
                if (empty > 0) {
                    buf[p++] = static_cast<char>('0' + empty);
                    empty    = 0;
                }
                buf[p++] = PieceChar[pc];
            }
        }
        if (empty > 0)
            buf[p++] = static_cast<char>('0' + empty);
        if (r > Stockfish::RANK_1)
            buf[p++] = '/';
    }

    buf[p++] = ' ';
    buf[p++] = (pos.side_to_move() == Stockfish::WHITE) ? 'w' : 'b';
    buf[p++] = ' ';

    size_t castling_start = p;
    if (pos.can_castle(Stockfish::WHITE_OO))
        buf[p++] = 'K';
    if (pos.can_castle(Stockfish::WHITE_OOO))
        buf[p++] = 'Q';
    if (pos.can_castle(Stockfish::BLACK_OO))
        buf[p++] = 'k';
    if (pos.can_castle(Stockfish::BLACK_OOO))
        buf[p++] = 'q';
    if (p == castling_start)
        buf[p++] = '-';

    buf[p++] = ' ';
    if (has_legal_ep && pos.ep_square() != Stockfish::SQ_NONE) {
        buf[p++] = static_cast<char>('a' + Stockfish::file_of(pos.ep_square()));
        buf[p++] = static_cast<char>('1' + Stockfish::rank_of(pos.ep_square()));
    } else {
        buf[p++] = '-';
    }
    return p;
}

inline void compute_position_key(const Stockfish::Position& pos, bool has_legal_ep, uint8_t key_out[16]) {
    char   buf[128];
    size_t len = build_canonical_fen(pos, has_legal_ep, buf);
    blake2b_128(buf, len, key_out);
}

inline int16_t encode_move_id(Stockfish::Move m, Stockfish::Color turn) {
    int               flip = (turn == Stockfish::WHITE) ? 0 : 56;
    Stockfish::Square from = m.from_sq();
    Stockfish::Square to   = m.to_sq();
    if (m.type_of() == Stockfish::CASTLING)
        to = Stockfish::make_square(to > from ? Stockfish::FILE_G : Stockfish::FILE_C, Stockfish::rank_of(from));
    int promo = (m.type_of() == Stockfish::PROMOTION) ? (static_cast<int>(m.promotion_type()) - 1) : 0;
    return static_cast<int16_t>((((static_cast<int>(from) ^ flip) * 64) + (static_cast<int>(to) ^ flip)) * 5 + promo);
}

inline std::string move_to_uci_std(Stockfish::Move m) {
    Stockfish::Square from = m.from_sq();
    Stockfish::Square to   = m.to_sq();
    if (m.type_of() == Stockfish::CASTLING)
        to = Stockfish::make_square(to > from ? Stockfish::FILE_G : Stockfish::FILE_C, Stockfish::rank_of(from));
    std::string s;
    s.reserve(5);
    s.push_back(static_cast<char>('a' + Stockfish::file_of(from)));
    s.push_back(static_cast<char>('1' + Stockfish::rank_of(from)));
    s.push_back(static_cast<char>('a' + Stockfish::file_of(to)));
    s.push_back(static_cast<char>('1' + Stockfish::rank_of(to)));
    if (m.type_of() == Stockfish::PROMOTION) {
        static constexpr char PromoChar[] = "  nbrq";
        s.push_back(PromoChar[m.promotion_type()]);
    }
    return s;
}

inline bool fill_nc_record(const Stockfish::Position&               pos,
                           const Stockfish::MoveList<Stockfish::LEGAL>& legal,
                           int                                        raw_ep_sq,
                           const std::vector<PvEntry>&                pvs,
                           NcRecord&                                  rec,
                           double                                     temperature_cp = 100.0) {
    const size_t n_legal = legal.size();
    if (n_legal < 2 || n_legal > MAX_MOVES || pvs.empty())
        return false;

    std::memset(&rec, 0, sizeof(NcRecord));
    std::fill(std::begin(rec.moves), std::end(rec.moves), static_cast<int16_t>(-1));

    const Stockfish::Color us   = pos.side_to_move();
    const int              flip = (us == Stockfish::WHITE) ? 0 : 56;

    for (int sq = 0; sq < 64; ++sq) {
        Stockfish::Piece pc = pos.piece_on(Stockfish::Square(sq));
        if (pc != Stockfish::NO_PIECE) {
            int pt  = static_cast<int>(Stockfish::type_of(pc));
            int col = (Stockfish::color_of(pc) == us) ? 0 : 6;
            rec.tokens[sq ^ flip] = static_cast<uint8_t>(pt + col);
        }
    }

    rec.meta[0]  = pos.can_castle(us & Stockfish::KING_SIDE) ? 1.0f : 0.0f;
    rec.meta[1]  = pos.can_castle(us & Stockfish::QUEEN_SIDE) ? 1.0f : 0.0f;
    rec.meta[2]  = pos.can_castle((~us) & Stockfish::KING_SIDE) ? 1.0f : 0.0f;
    rec.meta[3]  = pos.can_castle((~us) & Stockfish::QUEEN_SIDE) ? 1.0f : 0.0f;
    rec.meta[4]  = (raw_ep_sq >= 0) ? (static_cast<float>(raw_ep_sq ^ flip) / 63.0f) : -1.0f;
    rec.meta[5]  = 0.0f;
    rec.meta[6]  = 0.0f;
    rec.meta[7]  = 0.0f;
    rec.meta[8]  = pos.checkers() ? 1.0f : 0.0f;
    rec.meta[9]  = (us == Stockfish::WHITE) ? 1.0f : 0.0f;
    rec.meta[10] = 0.0f;
    rec.meta[11] = (raw_ep_sq >= 0) ? 1.0f : 0.0f;

    bool   has_legal_ep = false;
    size_t idx          = 0;
    for (const auto& m : legal) {
        if (m.type_of() == Stockfish::EN_PASSANT)
            has_legal_ep = true;
        rec.moves[idx++] = encode_move_id(m, us);
    }

    compute_position_key(pos, has_legal_ep, rec.key);

    std::array<size_t, 8>         matched_indices{};
    std::array<const PvEntry*, 8> matched_pvs{};
    std::array<double, 8>         ranks{};
    std::array<double, 8>         exp_vals{};
    size_t                        pv_count = 0;

    for (const auto& pv : pvs) {
        if (pv_count >= 8)
            break;
        size_t found = MAX_MOVES;
        size_t j     = 0;
        for (const auto& m : legal) {
            if (m == pv.move) {
                found = j;
                break;
            }
            ++j;
        }
        if (found == MAX_MOVES)
            continue;
        bool dup = false;
        for (size_t k = 0; k < pv_count; ++k) {
            if (matched_indices[k] == found) {
                dup = true;
                break;
            }
        }
        if (dup)
            continue;
        matched_indices[pv_count] = found;
        matched_pvs[pv_count]     = &pv;
        ranks[pv_count]           = pv.rank;
        rec.q[found]              = float_to_fp16(pv.q);
        rec.qmask[found]          = 1;
        ++pv_count;
    }
    if (pv_count == 0)
        return false;

    double max_rank = ranks[0];
    size_t best_k   = 0;
    for (size_t k = 1; k < pv_count; ++k) {
        if (ranks[k] > max_rank) {
            max_rank = ranks[k];
            best_k   = k;
        }
    }
    double sum_exp = 0.0;
    for (size_t k = 0; k < pv_count; ++k) {
        double e    = std::exp(std::max(-80.0, (ranks[k] - max_rank) / temperature_cp));
        exp_vals[k] = e;
        sum_exp += e;
    }
    for (size_t k = 0; k < pv_count; ++k) {
        float prob                     = static_cast<float>(exp_vals[k] / sum_exp);
        rec.policy[matched_indices[k]] = float_to_fp16(prob);
    }

    // Store best annotated action WDL
    const PvEntry& best_pv = *matched_pvs[best_k];
    rec.value[0]     = best_pv.wdl[0];
    rec.value[1]     = best_pv.wdl[1];
    rec.value[2]     = best_pv.wdl[2];
    rec.value_weight = 1.0f;
    rec.flags        = 0;
    return true;
}

class NpyShardWriter {
   public:
    NpyShardWriter(std::filesystem::path root, size_t shard_size = 16384) :
        root_(std::move(root)),
        shard_size_(shard_size) {
        std::filesystem::create_directories(root_);
        for (int s = 0; s < 3; ++s)
            buffers_[s].reserve(shard_size_);
    }

    void add(int split_idx, const NcRecord& rec) {
        buffers_[split_idx].push_back(rec);
        counts_[split_idx]++;
        if (buffers_[split_idx].size() >= shard_size_)
            flush_split(split_idx);
    }

    void flush_split(int split_idx) {
        static constexpr const char* SPLIT_NAMES[3] = {"train", "val", "test"};
        auto& buf = buffers_[split_idx];
        if (buf.empty())
            return;
        char fname[64];
        std::snprintf(fname, sizeof(fname), "%s-%06zu.npy", SPLIT_NAMES[split_idx], shards_[split_idx]);
        auto final_path = root_ / fname;
        auto tmp_path   = root_ / (std::string(fname) + ".tmp.npy");

        write_npy_file(tmp_path, buf.data(), buf.size());
        std::filesystem::rename(tmp_path, final_path);
        shards_[split_idx]++;
        buf.clear();
    }

    void close(const std::string& provenance_json = "{}") {
        for (int s = 0; s < 3; ++s)
            flush_split(s);
        std::ostringstream os;
        os << "{\n"
           << "  \"schema\": 2,\n"
           << "  \"counts\": {\n"
           << "    \"train\": " << counts_[0] << ",\n"
           << "    \"val\": " << counts_[1] << ",\n"
           << "    \"test\": " << counts_[2] << "\n"
           << "  },\n"
           << "  \"row_bytes\": " << sizeof(NcRecord) << ",\n"
           << "  \"provenance\": " << provenance_json << "\n"
           << "}\n";
        auto m_tmp   = root_ / "manifest.json.tmp";
        auto m_final = root_ / "manifest.json";
        {
            std::ofstream out(m_tmp, std::ios::binary | std::ios::trunc);
            auto          s = os.str();
            out.write(s.data(), static_cast<std::streamsize>(s.size()));
        }
        std::filesystem::rename(m_tmp, m_final);
    }

    size_t count(int s) const { return counts_[s]; }
    size_t total() const { return counts_[0] + counts_[1] + counts_[2]; }

   private:
    static void write_npy_file(const std::filesystem::path& path, const NcRecord* rows, size_t n) {
        std::string dict =
            "{'descr': [('tokens', '|u1', (64,)), ('meta', '<f4', (12,)), "
            "('moves', '<i2', (256,)), ('policy', '<f2', (256,)), "
            "('q', '<f2', (256,)), ('qmask', '|b1', (256,)), "
            "('value', '<f4', (3,)), ('value_weight', '<f4'), "
            "('key', '|u1', (16,)), ('flags', '|u1')], "
            "'fortran_order': False, 'shape': ("
            + std::to_string(n) + ",), }";

        // Pad total header (10 + padded_len) to a multiple of 64 bytes ending in '\n'
        size_t total = 10 + dict.size() + 1;
        size_t pad   = (64 - (total % 64)) % 64;
        dict.append(pad, ' ');
        dict.push_back('\n');

        uint16_t header_len = static_cast<uint16_t>(dict.size());
        uint8_t  preamble[10] = {
            0x93, 'N', 'U', 'M', 'P', 'Y',
            0x01, 0x00,
            static_cast<uint8_t>(header_len & 0xFFu),
            static_cast<uint8_t>((header_len >> 8) & 0xFFu),
        };

        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(preamble), 10);
        out.write(dict.data(), static_cast<std::streamsize>(dict.size()));
        out.write(reinterpret_cast<const char*>(rows), static_cast<std::streamsize>(n * sizeof(NcRecord)));
    }

    std::filesystem::path  root_;
    size_t                 shard_size_;
    std::array<std::vector<NcRecord>, 3> buffers_;
    std::array<size_t, 3>  counts_{0, 0, 0};
    std::array<size_t, 3>  shards_{0, 0, 0};
};

}  // namespace nc
