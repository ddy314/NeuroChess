// Multi-game batched MCTS self-play generator (KataGo Playout Cap + Policy
// Target Pruning, Wu 2019; and Gumbel Sequential Halving, Danihelka 2022).
#include "mcts.hpp"
#include "tablebase.hpp"
#include "trt_inference.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <list>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

double elapsed_sec(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct Options {
  std::string plan, out, openings, syzygy, mode = "katago", gumbel_complete = "vmix";
  int games = 64, concurrency = 64, batch = 64, max_plies = 240, random_open_plies = 2;
  int full_sims = 384, fast_sims = 48, temp_plies = 16, resign_plies = 4;
  int gumbel_sims = 48, gumbel_k = 16, log_every = 16;
  size_t cache = 65536;
  float q_prior_beta = 2.0f, neural_q_weight = 1.0f, cpuct = 1.5f, fpu = 0.2f;
  float p_full = 0.25f, forced_k = 2.0f, dirichlet_alpha = 0.3f, dirichlet_eps = 0.25f;
  float temp = 1.0f, final_temp = 0.1f, resign_threshold = 0.96f, no_resign_prob = 0.10f;
  float c_visit = 50.0f, c_scale = 1.0f;
  bool history_free = true, record_fast = false, beta_set = false;
  uint64_t seed = 42;
};

Options parse_args(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto val = [&] {
      if (i + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
      return std::string(argv[++i]);
    };
    if (arg == "--engine") o.plan = val();
    else if (arg == "--out") o.out = val();
    else if (arg == "--openings") o.openings = val();
    else if (arg == "--syzygy") o.syzygy = val();
    else if (arg == "--mode") o.mode = val();
    else if (arg == "--gumbel-complete") o.gumbel_complete = val();
    else if (arg == "--games") o.games = std::stoi(val());
    else if (arg == "--concurrency") o.concurrency = std::stoi(val());
    else if (arg == "--batch") o.batch = std::stoi(val());
    else if (arg == "--cache") {
      auto n = std::stoll(val());
      if (n < 0) throw std::runtime_error("Negative cache size");
      o.cache = size_t(n);
    }
    else if (arg == "--max-plies") o.max_plies = std::stoi(val());
    else if (arg == "--random-open-plies") o.random_open_plies = std::stoi(val());
    else if (arg == "--full-sims") o.full_sims = std::stoi(val());
    else if (arg == "--fast-sims") o.fast_sims = std::stoi(val());
    else if (arg == "--p-full") o.p_full = std::stof(val());
    else if (arg == "--forced-k") o.forced_k = std::stof(val());
    else if (arg == "--dirichlet-alpha") o.dirichlet_alpha = std::stof(val());
    else if (arg == "--dirichlet-eps") o.dirichlet_eps = std::stof(val());
    else if (arg == "--temp") o.temp = std::stof(val());
    else if (arg == "--temp-plies") o.temp_plies = std::stoi(val());
    else if (arg == "--final-temp") o.final_temp = std::stof(val());
    else if (arg == "--resign-threshold") o.resign_threshold = std::stof(val());
    else if (arg == "--resign-plies") o.resign_plies = std::stoi(val());
    else if (arg == "--no-resign-prob") o.no_resign_prob = std::stof(val());
    else if (arg == "--gumbel-sims") o.gumbel_sims = std::stoi(val());
    else if (arg == "--gumbel-k") o.gumbel_k = std::stoi(val());
    else if (arg == "--c-visit") o.c_visit = std::stof(val());
    else if (arg == "--c-scale") o.c_scale = std::stof(val());
    else if (arg == "--q-prior-beta") { o.q_prior_beta = std::stof(val()); o.beta_set = true; }
    else if (arg == "--neural-q-weight") o.neural_q_weight = std::stof(val());
    else if (arg == "--cpuct") o.cpuct = std::stof(val());
    else if (arg == "--fpu") o.fpu = std::stof(val());
    else if (arg == "--history-free") o.history_free = true;
    else if (arg == "--no-history-free") o.history_free = false;
    else if (arg == "--record-fast") o.record_fast = true;
    else if (arg == "--seed") o.seed = std::stoull(val());
    else if (arg == "--log-every") o.log_every = std::stoi(val());
    else throw std::runtime_error("Unknown option: " + arg);
  }
  if (o.plan.empty() || o.out.empty())
    throw std::runtime_error("Required: --engine PLAN --out OUTPUT.jsonl");
  if (o.mode != "katago" && o.mode != "gumbel")
    throw std::runtime_error("--mode must be 'katago' or 'gumbel'");
  if (o.gumbel_complete != "vmix" && o.gumbel_complete != "neural_q")
    throw std::runtime_error("--gumbel-complete must be 'vmix' or 'neural_q'");
  if (!o.beta_set && o.mode == "gumbel") o.q_prior_beta = 0.0f;
  if (o.games < 1 || o.concurrency < 1 || o.concurrency > 64 || o.batch < 1 || o.batch > 64)
    throw std::runtime_error("Invalid games/concurrency/batch bounds (1..64)");
  if (o.fast_sims < 1 || o.full_sims < 1 || o.gumbel_sims < 2 || o.gumbel_k < 2)
    throw std::runtime_error("Invalid simulation counts");
  o.concurrency = std::min(o.concurrency, o.games);
  o.batch = std::min(o.batch, std::max(o.concurrency, 1));
  return o;
}

std::vector<std::string> load_openings(const std::string &path) {
  std::vector<std::string> fens;
  if (!path.empty()) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open openings file: " + path);
    std::string line;
    while (std::getline(in, line)) {
      auto start = line.find_first_not_of(" \t\r\n");
      if (start == std::string::npos || line[start] == '#') continue;
      auto end = line.find_last_not_of(" \t\r\n");
      fens.push_back(line.substr(start, end - start + 1));
    }
  }
  if (fens.empty()) fens.push_back(constants::STARTPOS);
  return fens;
}

struct CachedOutput {
  std::vector<float> logits, neural_q;
  float value;
};
struct Input {
  std::array<uint8_t, 64> tokens;
  std::array<float, 12> meta;
  std::array<int16_t, 256> ids;
};
struct Miss {
  std::string key;
  Input input;
  int legal;
  std::vector<int> jobs;
};

struct RecordedPos {
  std::string initial_fen;
  std::vector<std::string> moves;
  std::string pos_fen;
  bool stm_white = true;
  bool is_full = true;
  int sims = 0;
  float root_v = 0.f;
  std::vector<std::pair<std::string, float>> policy;
  std::vector<std::tuple<std::string, float, int>> q;
};

struct GameSlot {
  enum class Stage { Idle, NeedRoot, NeedSearch, Ready };
  int slot_idx = 0;
  bool active = false;
  Stage stage = Stage::Idle;
  std::string initial_fen;
  std::vector<std::string> moves;
  Board board;
  bool repeated = false;
  bool is_full = false;
  bool disable_resign = false;
  int resign_streak = 0;
  int resign_sign = 0;
  int gumbel_phase = 0;
  int gumbel_phases = 1;
  std::vector<float> gumbel_noise;
  std::vector<float> gumbel_raw_logits;
  std::vector<RecordedPos> buffer;
};

float gumbel_sigma(float q_signed, int max_visits, float c_visit, float c_scale) {
  const float q01 = 0.5f * (std::clamp(q_signed, -1.f, 1.f) + 1.f);
  return (c_visit + float(max_visits)) * c_scale * q01;
}

float edge_q_estimate(const Tree &t, const Edge &e, float fallback, const Config &cfg) {
  if (e.child >= 0 && t.nodes[e.child].solved != Unknown)
    return float(-t.nodes[e.child].solved);
  if (std::isfinite(e.neural_q)) {
    if (cfg.neural_q_weight > 0.f)
      return (e.total + cfg.neural_q_weight * e.neural_q) / (e.visits + cfg.neural_q_weight);
    return e.visits ? e.q() : e.neural_q;
  }
  return e.visits ? e.q() : fallback;
}

float gumbel_q_hat(const Tree &t, const Edge &e, float v_fallback) {
  if (e.child >= 0 && t.nodes[e.child].solved != Unknown)
    return float(-t.nodes[e.child].solved);
  if (e.visits > 0)
    return std::clamp(e.q(), -1.f, 1.f);
  if (std::isfinite(e.neural_q))
    return e.neural_q;
  return v_fallback;
}

class SelfPlayRunner {
  const Options &opts;
  nc_native::TrtInference &network;
  nc_native::Tablebase tablebase;
  Engine engine;
  std::mt19937_64 rng;
  std::vector<std::string> openings;
  size_t next_opening = 0;

  using CacheList = std::list<std::pair<std::string, CachedOutput>>;
  CacheList cache;
  std::unordered_map<std::string, CacheList::iterator> lookup;
  std::vector<uint8_t> tokens;
  std::vector<float> meta;
  std::vector<int16_t> ids;
  std::vector<int> counts, jobids, selected;
  std::vector<float> policy_buf, q_buf, values_buf;
  std::vector<GameSlot> slots;

  std::ofstream out_file;
  int started_games = 0, completed_games = 0;
  int wins_w = 0, draws = 0, wins_b = 0, resigns = 0;
  uint64_t total_positions = 0;
  Clock::time_point t_start;

  std::string make_key(const Input &input, int legal) const {
    auto m = input.meta;
    if (opts.history_free) {
      for (int i : {5, 6, 7, 10}) m[i] = 0.f;
    }
    std::string result(reinterpret_cast<const char *>(input.tokens.data()), 64);
    result.append(reinterpret_cast<const char *>(m.data()), 12 * sizeof(float));
    result.append(reinterpret_cast<const char *>(input.ids.data()), legal * sizeof(int16_t));
    return result;
  }

  void add_selected(int job, const float *logits, const float *neural_q, float value, int legal) {
    const size_t offset = selected.size() * Capacity;
    selected.push_back(job);
    if (policy_buf.size() < offset + Capacity) policy_buf.resize(offset + Capacity);
    std::copy_n(logits, legal, policy_buf.data() + offset);
    if (neural_q) {
      if (q_buf.size() < offset + Capacity) q_buf.resize(offset + Capacity);
      std::copy_n(neural_q, legal, q_buf.data() + offset);
    }
    values_buf.push_back(value);
  }

  void submit_selected() {
    if (selected.empty()) return;
    engine.submit_some(selected.data(), policy_buf.data(),
                       network.has_neural_q() ? q_buf.data() : nullptr,
                       values_buf.data(), selected.size());
    selected.clear();
    values_buf.clear();
  }

  void store_cache(const std::string &k, const float *logits, const float *neural_q, float value, int legal) {
    if (!opts.cache) return;
    CachedOutput out{{logits, logits + legal}, {}, value};
    if (neural_q) out.neural_q.assign(neural_q, neural_q + legal);
    auto found = lookup.find(k);
    if (found != lookup.end()) {
      found->second->second = std::move(out);
      cache.splice(cache.end(), cache, found->second);
    } else {
      cache.emplace_back(k, std::move(out));
      lookup.emplace(k, std::prev(cache.end()));
    }
    while (cache.size() > opts.cache) {
      lookup.erase(cache.front().first);
      cache.pop_front();
    }
  }

  std::string moves_string(const std::vector<std::string> &mvs) const {
    std::string out;
    for (size_t i = 0; i < mvs.size(); ++i) {
      if (i) out.push_back(' ');
      out += mvs[i];
    }
    return out;
  }

  void start_new_game(GameSlot &s) {
    ++started_games;
    s.active = true;
    s.stage = GameSlot::Stage::Idle;
    s.initial_fen = openings[next_opening++ % openings.size()];
    s.moves.clear();
    s.board = Board(s.initial_fen);
    s.repeated = false;
    s.resign_streak = 0;
    s.resign_sign = 0;
    s.buffer.clear();
    std::uniform_real_distribution<float> uni(0.f, 1.f);
    s.disable_resign = uni(rng) < opts.no_resign_prob;

    for (int k = 0; k < opts.random_open_plies; ++k) {
      Movelist legal;
      movegen::legalmoves(legal, s.board);
      if (terminal(s.board, legal, s.repeated) != Unknown || legal.empty()) break;
      std::uniform_int_distribution<int> pick(0, int(legal.size()) - 1);
      Move m = legal[pick(rng)];
      s.moves.push_back(uci::moveToUci(m));
      s.board.makeMove(m);
      s.repeated = s.repeated || s.board.isRepetition(1);
    }
    engine.trees[s.slot_idx].reset();
  }

  void finish_game(GameSlot &s, float result_white, bool was_resign) {
    ++completed_games;
    if (result_white > 0.5f) ++wins_w;
    else if (result_white < -0.5f) ++wins_b;
    else ++draws;
    if (was_resign) ++resigns;

    for (const auto &rec : s.buffer) {
      const float game_z = rec.stm_white ? result_white : -result_white;
      std::ostringstream line;
      line << "{\"fen\":\"" << rec.initial_fen << "\",\"moves\":[";
      for (size_t i = 0; i < rec.moves.size(); ++i) {
        if (i) line << ",";
        line << "\"" << rec.moves[i] << "\"";
      }
      line << "],\"pos_fen\":\"" << rec.pos_fen << "\",\"policy\":[";
      for (size_t i = 0; i < rec.policy.size(); ++i) {
        if (i) line << ",";
        line << "[\"" << rec.policy[i].first << "\"," << std::setprecision(6) << rec.policy[i].second << "]";
      }
      line << "],\"q\":[";
      for (size_t i = 0; i < rec.q.size(); ++i) {
        if (i) line << ",";
        line << "[\"" << std::get<0>(rec.q[i]) << "\"," << std::setprecision(6)
             << std::get<1>(rec.q[i]) << "," << std::get<2>(rec.q[i]) << "]";
      }
      line << "],\"root_v\":" << std::setprecision(6) << rec.root_v
           << ",\"game_z\":" << std::setprecision(2) << game_z
           << ",\"sims\":" << rec.sims
           << ",\"mode\":\"" << opts.mode
           << "\",\"full\":" << (rec.is_full ? "true" : "false") << "}\n";
      out_file << line.str();
      ++total_positions;
    }
    out_file.flush();
    s.buffer.clear();
    s.active = false;
    s.stage = GameSlot::Stage::Idle;
    engine.trees[s.slot_idx].reset();

    if (completed_games % opts.log_every == 0 || completed_games == opts.games) {
      const double sec = std::max(1e-3, elapsed_sec(t_start));
      std::cerr << "[selfplay] games=" << completed_games << "/" << opts.games
                << " | pos=" << total_positions << " (" << std::fixed << std::setprecision(1)
                << total_positions / sec << " pos/s)"
                << " | sims=" << engine.stats.sims << " (" << engine.stats.sims / sec << " sims/s)"
                << " | W/D/L=" << wins_w << "/" << draws << "/" << wins_b
                << " | resigns=" << resigns << '\n';
    }
  }

  void apply_dirichlet_noise(Tree &t) {
    auto &n = t.nodes[0];
    if (n.count <= 1 || opts.dirichlet_eps <= 0.f) return;
    std::gamma_distribution<float> gamma(opts.dirichlet_alpha, 1.f);
    std::vector<float> noise(n.count);
    float sum = 0.f;
    for (int j = 0; j < n.count; ++j) {
      noise[j] = std::max(1e-8f, gamma(rng));
      sum += noise[j];
    }
    const float eps = opts.dirichlet_eps;
    float p_sum = 0.f;
    for (int j = 0; j < n.count; ++j) {
      auto &e = t.edges[n.begin + j];
      e.prior = (1.f - eps) * e.prior + eps * (noise[j] / sum);
      p_sum += e.prior;
    }
    for (int j = 0; j < n.count; ++j)
      t.edges[n.begin + j].prior /= std::max(1e-12f, p_sum);
    std::stable_sort(t.edges.begin() + n.begin, t.edges.begin() + n.begin + n.count,
                     [](const Edge &a, const Edge &b) { return a.prior > b.prior; });
  }

  void init_gumbel_root(GameSlot &s, Tree &t) {
    const auto &n = t.nodes[0];
    s.gumbel_noise.resize(n.count);
    s.gumbel_raw_logits.resize(n.count);
    std::uniform_real_distribution<double> uni(1e-7, 1.0 - 1e-7);

    std::vector<std::pair<float, int>> ranked;
    ranked.reserve(n.count);
    for (int j = 0; j < n.count; ++j) {
      const auto &e = t.edges[n.begin + j];
      const float g = float(-std::log(-std::log(uni(rng))));
      s.gumbel_noise[j] = g;
      s.gumbel_raw_logits[j] = e.raw_logit;
      if (e.child >= 0 && t.nodes[e.child].solved == 1) continue;
      ranked.emplace_back(g + e.raw_logit, j);
    }
    if (ranked.empty()) {
      for (int j = 0; j < n.count; ++j)
        ranked.emplace_back(s.gumbel_noise[j] + s.gumbel_raw_logits[j], j);
    }
    std::sort(ranked.begin(), ranked.end(),
              [](const auto &a, const auto &b) { return a.first > b.first; });

    const int max_m = std::min({opts.gumbel_k, int(ranked.size()), std::max(2, opts.gumbel_sims / 2)});
    if (max_m <= 1) {
      s.stage = GameSlot::Stage::Ready;
      return;
    }
    t.gumbel_candidates.clear();
    t.gumbel_scores.clear();
    for (int i = 0; i < max_m; ++i) {
      t.gumbel_candidates.push_back(n.begin + ranked[i].second);
      t.gumbel_scores.push_back(ranked[i].first);
    }
    s.gumbel_phase = 0;
    s.gumbel_phases = std::max(1, int(std::ceil(std::log2(double(max_m)))));
    const int k_r = int(t.gumbel_candidates.size());
    const int v_phase = std::max(1, opts.gumbel_sims / (s.gumbel_phases * k_r));
    t.target_sims = std::min(opts.gumbel_sims, t.done + k_r * v_phase);
    t.gumbel_root = true;
    t.pause_after_root = false;
    s.stage = GameSlot::Stage::NeedSearch;
  }

  void advance_gumbel_phase(GameSlot &s, Tree &t) {
    const auto &n = t.nodes[0];
    int max_visits = 0;
    for (int j = 0; j < n.count; ++j)
      max_visits = std::max(max_visits, t.edges[n.begin + j].visits);

    std::vector<std::tuple<float, int, int>> scored; // score, edge_idx, orig_j
    scored.reserve(t.gumbel_candidates.size());
    for (int ei : t.gumbel_candidates) {
      const int j = ei - n.begin;
      const auto &e = t.edges[ei];
      const float q = gumbel_q_hat(t, e, n.value);
      const float sig = gumbel_sigma(q, max_visits, opts.c_visit, opts.c_scale);
      scored.emplace_back(s.gumbel_noise[j] + s.gumbel_raw_logits[j] + sig, ei, j);
    }
    std::sort(scored.begin(), scored.end(),
              [](const auto &a, const auto &b) { return std::get<0>(a) > std::get<0>(b); });

    const int next_k = std::max(1, int(scored.size()) / 2);
    t.gumbel_candidates.clear();
    t.gumbel_scores.clear();
    for (int i = 0; i < next_k; ++i) {
      t.gumbel_candidates.push_back(std::get<1>(scored[i]));
      t.gumbel_scores.push_back(std::get<0>(scored[i]));
    }
    ++s.gumbel_phase;
    if (next_k <= 1 || s.gumbel_phase >= s.gumbel_phases || t.done >= opts.gumbel_sims) {
      t.gumbel_root = false;
      s.stage = GameSlot::Stage::Ready;
      return;
    }
    const int rem = opts.gumbel_sims - t.done;
    const int rem_phases = std::max(1, s.gumbel_phases - s.gumbel_phase);
    const int v_phase = std::max(1, rem / (rem_phases * next_k));
    const int want = (s.gumbel_phase + 1 == s.gumbel_phases) ? opts.gumbel_sims : std::min(opts.gumbel_sims, t.done + next_k * v_phase);
    t.target_sims = want;
  }

  size_t sample_index(const std::vector<float> &probs, float temperature) {
    size_t best_i = 0;
    float best_p = -1.f;
    for (size_t i = 0; i < probs.size(); ++i) {
      if (probs[i] > best_p) {
        best_p = probs[i];
        best_i = i;
      }
    }
    if (temperature <= 0.05f || probs.size() <= 1) return best_i;
    std::vector<double> adj(probs.size(), 0.0);
    double sum = 0.0;
    const double inv_t = 1.0 / double(temperature);
    for (size_t i = 0; i < probs.size(); ++i) {
      if (probs[i] > 0.f) {
        adj[i] = std::pow(double(probs[i]), inv_t);
        sum += adj[i];
      }
    }
    if (sum <= 0.0) return best_i;
    std::discrete_distribution<size_t> dist(adj.begin(), adj.end());
    return dist(rng);
  }

  void finalize_move(GameSlot &s) {
    auto &t = *engine.trees[s.slot_idx];
    const auto &n = t.nodes[0];
    const int ply = int(s.moves.size());
    const float temp = (ply < opts.temp_plies) ? opts.temp : opts.final_temp;

    RecordedPos rec;
    rec.initial_fen = s.initial_fen;
    rec.moves = s.moves;
    rec.pos_fen = s.board.getFen();
    rec.stm_white = (s.board.sideToMove() == Color::WHITE);
    rec.is_full = s.is_full;
    rec.sims = t.done;

    bool has_non_loss = false;
    for (int j = 0; j < n.count; ++j) {
      const auto &e = t.edges[n.begin + j];
      if (!e.pruned && (e.child < 0 || t.nodes[e.child].solved != 1)) {
        has_non_loss = true;
        break;
      }
    }

    // Visit-weighted search value
    double v_sum = 0.0;
    int v_den = 0;
    for (int j = 0; j < n.count; ++j) {
      const auto &e = t.edges[n.begin + j];
      if (e.visits > 0) {
        v_sum += double(e.visits) * double(edge_q_estimate(t, e, n.value, engine.c));
        v_den += e.visits;
      }
    }
    rec.root_v = (n.solved != Unknown) ? float(n.solved) : (v_den > 0 ? float(v_sum / v_den) : n.value);

    Move chosen = Move::NO_MOVE;
    if (n.solved != Unknown) {
      // Exact solved root: put mass uniformly/best onto winning or drawing moves
      std::vector<int> best_edges;
      for (int j = 0; j < n.count; ++j) {
        const auto &e = t.edges[n.begin + j];
        const int sv = e.child < 0 ? Unknown : t.nodes[e.child].solved;
        if (sv == -n.solved) best_edges.push_back(n.begin + j);
      }
      if (best_edges.empty()) {
        for (int j = 0; j < n.count; ++j) best_edges.push_back(n.begin + j);
      }
      chosen = t.edges[best_edges[0]].move;
      const float u = 1.f / float(best_edges.size());
      for (int ei : best_edges)
        rec.policy.emplace_back(uci::moveToUci(t.edges[ei].move), u);
    } else if (opts.mode == "katago") {
      std::vector<float> pruned_visits(n.count, 0.f);
      if (s.is_full && t.forced_playouts_k > 0.f && n.visits > 0) {
        int best_j = 0;
        for (int j = 0; j < n.count; ++j) {
          const auto &e = t.edges[n.begin + j];
          const auto &eb = t.edges[n.begin + best_j];
          const bool e_bad = has_non_loss && e.child >= 0 && t.nodes[e.child].solved == 1;
          const bool b_bad = has_non_loss && eb.child >= 0 && t.nodes[eb.child].solved == 1;
          if (!e_bad && (b_bad || e.visits > eb.visits ||
                         (e.visits == eb.visits && edge_q_estimate(t, e, n.value, engine.c) >
                                                   edge_q_estimate(t, eb, n.value, engine.c))))
            best_j = j;
        }
        const auto &eb = t.edges[n.begin + best_j];
        const float sum_n = float(std::max(1, n.visits));
        const float scale = engine.c.cpuct * std::sqrt(sum_n);
        const float puct_best = edge_q_estimate(t, eb, n.value, engine.c) + scale * eb.prior / float(1 + eb.visits);
        const float sqrt_n = std::sqrt(sum_n);

        for (int j = 0; j < n.count; ++j) {
          const auto &e = t.edges[n.begin + j];
          if (j == best_j) {
            pruned_visits[j] = float(e.visits);
            continue;
          }
          if (e.visits == 0 || (has_non_loss && e.child >= 0 && t.nodes[e.child].solved == 1))
            continue;
          const float q_e = edge_q_estimate(t, e, n.value, engine.c);
          const int n_forced = int(std::floor(t.forced_playouts_k * e.prior * sqrt_n));
          const float gap = puct_best - q_e;
          int n_min = (gap > 1e-6f) ? (int(std::ceil(scale * e.prior / gap)) - 1) : e.visits;
          int n_keep = std::max(0, std::max(e.visits - n_forced, n_min));
          n_keep = std::min(n_keep, e.visits);
          if (n_keep <= 1) n_keep = 0;
          pruned_visits[j] = float(n_keep);
        }
      } else {
        for (int j = 0; j < n.count; ++j) {
          const auto &e = t.edges[n.begin + j];
          if (has_non_loss && e.child >= 0 && t.nodes[e.child].solved == 1) continue;
          pruned_visits[j] = float(e.visits);
        }
      }

      float p_sum = std::accumulate(pruned_visits.begin(), pruned_visits.end(), 0.f);
      if (p_sum <= 0.f) {
        int fb = 0;
        for (int j = 0; j < n.count; ++j)
          if (t.edges[n.begin + j].visits > t.edges[n.begin + fb].visits) fb = j;
        pruned_visits[fb] = 1.f;
        p_sum = 1.f;
      }
      for (float &v : pruned_visits) v /= p_sum;
      for (int j = 0; j < n.count; ++j) {
        if (pruned_visits[j] > 0.f)
          rec.policy.emplace_back(uci::moveToUci(t.edges[n.begin + j].move), pruned_visits[j]);
      }
      chosen = t.edges[n.begin + sample_index(pruned_visits, temp)].move;
    } else {
      // Gumbel completed-Q improved policy + selected move
      double max_l = -1e30;
      for (float l : s.gumbel_raw_logits) max_l = std::max(max_l, double(l));
      std::vector<double> pi_net(n.count, 0.0);
      double sum_pi = 0.0;
      for (int j = 0; j < n.count; ++j) {
        pi_net[j] = std::exp(double(s.gumbel_raw_logits[j]) - max_l);
        sum_pi += pi_net[j];
      }
      for (double &p : pi_net) p /= std::max(1e-12, sum_pi);

      int sum_visits = 0, max_visits = 0;
      double visited_pi_sum = 0.0, weighted_q_sum = 0.0;
      for (int j = 0; j < n.count; ++j) {
        const auto &e = t.edges[n.begin + j];
        sum_visits += e.visits;
        max_visits = std::max(max_visits, e.visits);
        if (e.visits > 0) {
          const double q = double(gumbel_q_hat(t, e, n.value));
          visited_pi_sum += pi_net[j];
          weighted_q_sum += pi_net[j] * q;
        }
      }
      double v_mix = double(n.value);
      if (sum_visits > 0 && visited_pi_sum > 1e-8) {
        v_mix = (double(n.value) + (double(sum_visits) / visited_pi_sum) * weighted_q_sum) /
                (1.0 + double(sum_visits));
      }
      v_mix = std::clamp(v_mix, -1.0, 1.0);

      std::vector<double> improved_logits(n.count);
      double max_imp = -1e30;
      for (int j = 0; j < n.count; ++j) {
        const auto &e = t.edges[n.begin + j];
        float comp_q = float(v_mix);
        if (e.child >= 0 && t.nodes[e.child].solved != Unknown)
          comp_q = float(-t.nodes[e.child].solved);
        else if (e.visits > 0)
          comp_q = gumbel_q_hat(t, e, float(v_mix));
        else if (opts.gumbel_complete == "neural_q" && std::isfinite(e.neural_q))
          comp_q = e.neural_q;
        improved_logits[j] = double(s.gumbel_raw_logits[j]) +
                             double(gumbel_sigma(comp_q, max_visits, opts.c_visit, opts.c_scale));
        max_imp = std::max(max_imp, improved_logits[j]);
      }
      double sum_imp = 0.0;
      for (int j = 0; j < n.count; ++j) {
        improved_logits[j] = std::exp(improved_logits[j] - max_imp);
        sum_imp += improved_logits[j];
      }
      for (int j = 0; j < n.count; ++j) {
        const float p = float(improved_logits[j] / std::max(1e-12, sum_imp));
        if (p > 1e-5f)
          rec.policy.emplace_back(uci::moveToUci(t.edges[n.begin + j].move), p);
      }

      // Select played move: argmax over surviving Gumbel candidates by g + logit + sigma(q)
      if (!t.gumbel_candidates.empty()) {
        int best_ei = t.gumbel_candidates[0];
        float best_sc = -1e30f;
        for (int ei : t.gumbel_candidates) {
          const int j = ei - n.begin;
          const auto &e = t.edges[ei];
          if (has_non_loss && e.child >= 0 && t.nodes[e.child].solved == 1) continue;
          const float sc = s.gumbel_noise[j] + s.gumbel_raw_logits[j] +
                           gumbel_sigma(gumbel_q_hat(t, e, float(v_mix)), max_visits, opts.c_visit, opts.c_scale);
          if (sc > best_sc) {
            best_sc = sc;
            best_ei = ei;
          }
        }
        chosen = t.edges[best_ei].move;
      } else {
        std::vector<float> pvec;
        for (int j = 0; j < n.count; ++j) pvec.push_back(float(improved_logits[j] / std::max(1e-12, sum_imp)));
        chosen = t.edges[n.begin + sample_index(pvec, temp)].move;
      }
    }

    for (int j = 0; j < n.count; ++j) {
      const auto &e = t.edges[n.begin + j];
      if (e.visits > 0) {
        const float raw_q = (e.child >= 0 && t.nodes[e.child].solved != Unknown)
                                ? float(-t.nodes[e.child].solved)
                                : std::clamp(e.q(), -1.f, 1.f);
        rec.q.emplace_back(uci::moveToUci(e.move), raw_q, e.visits);
      }
    }

    if (s.is_full || opts.record_fast)
      s.buffer.push_back(std::move(rec));

    // Check resign criterion (symmetric White-perspective sign)
    if (!s.disable_resign && opts.resign_threshold < 1.0f) {
      const float white_v = rec.stm_white ? rec.root_v : -rec.root_v;
      if (std::abs(white_v) >= opts.resign_threshold) {
        const int sign = white_v > 0.f ? 1 : -1;
        if (sign == s.resign_sign) ++s.resign_streak;
        else { s.resign_sign = sign; s.resign_streak = 1; }
        if (s.resign_streak >= opts.resign_plies) {
          finish_game(s, float(sign), true);
          return;
        }
      } else {
        s.resign_streak = 0;
        s.resign_sign = 0;
      }
    }

    if (chosen == Move::NO_MOVE) chosen = t.edges[n.begin].move;
    s.moves.push_back(uci::moveToUci(chosen));
    s.board.makeMove(chosen);
    s.repeated = s.repeated || s.board.isRepetition(1);
    s.stage = GameSlot::Stage::Idle;
  }

  void prepare_idle_slots() {
    std::uniform_real_distribution<float> uni(0.f, 1.f);
    for (auto &s : slots) {
      while (true) {
        if (!s.active) {
          if (started_games >= opts.games) break;
          start_new_game(s);
        }
        if (s.stage != GameSlot::Stage::Idle) break;

        Movelist legal;
        movegen::legalmoves(legal, s.board);
        const int term = terminal(s.board, legal, s.repeated);
        if (term != Unknown) {
          const float white_res = (term == -1) ? (s.board.sideToMove() == Color::WHITE ? -1.f : 1.f) : 0.f;
          finish_game(s, white_res, false);
          continue;
        }
        if (int(s.moves.size()) >= opts.max_plies) {
          finish_game(s, 0.f, false);
          continue;
        }
        if (legal.size() == 1) {
          Move m = legal[0];
          s.moves.push_back(uci::moveToUci(m));
          s.board.makeMove(m);
          s.repeated = s.repeated || s.board.isRepetition(1);
          continue;
        }
        Move tb_move = tablebase.probe(s.board, s.repeated);
        if (tb_move != Move::NO_MOVE) {
          s.moves.push_back(uci::moveToUci(tb_move));
          s.board.makeMove(tb_move);
          s.repeated = s.repeated || s.board.isRepetition(1);
          continue;
        }

        s.is_full = (opts.mode == "gumbel") || (uni(rng) < opts.p_full);
        const bool want_reuse = (opts.mode == "katago" && !s.is_full);
        if (!want_reuse) engine.trees[s.slot_idx].reset();

        const std::string hist_str = moves_string(s.moves);
        nc_start(&engine, s.slot_idx, s.initial_fen.c_str(), hist_str.c_str());
        auto &t = *engine.trees[s.slot_idx];
        if (opts.mode == "katago") {
          if (s.is_full) {
            t.target_sims = opts.full_sims;
            t.pause_after_root = true;
            t.forced_playouts_k = 0.f;
            s.stage = GameSlot::Stage::NeedRoot;
          } else {
            t.target_sims = opts.fast_sims;
            t.pause_after_root = false;
            t.forced_playouts_k = 0.f;
            s.stage = GameSlot::Stage::NeedSearch;
          }
        } else {
          t.target_sims = opts.gumbel_sims;
          t.pause_after_root = true;
          t.gumbel_root = false;
          s.stage = GameSlot::Stage::NeedRoot;
        }
        break;
      }
    }
  }

  void advance_ready_slots() {
    for (auto &s : slots) {
      if (!s.active || !engine.trees[s.slot_idx]) continue;
      auto &t = *engine.trees[s.slot_idx];
      if (!t.inflight && s.stage == GameSlot::Stage::NeedRoot) {
        if (t.nodes[0].solved != Unknown) {
          t.pause_after_root = false;
          s.stage = GameSlot::Stage::Ready;
        } else if (t.nodes[0].expanded) {
          if (opts.mode == "katago") {
            apply_dirichlet_noise(t);
            t.forced_playouts_k = opts.forced_k;
            t.pause_after_root = false;
            s.stage = GameSlot::Stage::NeedSearch;
          } else {
            init_gumbel_root(s, t);
          }
        }
      }
      if (!t.inflight && s.stage == GameSlot::Stage::NeedSearch) {
        const int cap = t.target_sims > 0 ? t.target_sims : opts.fast_sims;
        if (t.nodes[0].solved != Unknown || t.done >= cap) {
          if (opts.mode == "gumbel" && t.nodes[0].solved == Unknown && t.done < opts.gumbel_sims &&
              s.gumbel_phase + 1 < s.gumbel_phases) {
            advance_gumbel_phase(s, t);
          } else {
            t.gumbel_root = false;
            s.stage = GameSlot::Stage::Ready;
          }
        }
      }
      if (s.stage == GameSlot::Stage::Ready)
        finalize_move(s);
    }
  }

  bool pump_one_step() {
    std::vector<Miss> pool;
    pool.reserve(opts.batch);
    int added = 0;
    while (int(pool.size()) < opts.batch) {
      const int n = engine.append(opts.batch - int(pool.size()), tokens.data(), meta.data(),
                                  ids.data(), counts.data(), jobids.data());
      if (!n) break;
      added += n;
      for (int i = 0; i < n; ++i) {
        Input input;
        std::copy_n(tokens.data() + i * 64, 64, input.tokens.data());
        std::copy_n(meta.data() + i * 12, 12, input.meta.data());
        std::copy_n(ids.data() + i * 256, 256, input.ids.data());
        auto k = make_key(input, counts[i]);
        auto found = lookup.find(k);
        if (opts.cache && found != lookup.end()) {
          const auto &hit = found->second->second;
          add_selected(jobids[i], hit.logits.data(),
                       hit.neural_q.empty() ? nullptr : hit.neural_q.data(),
                       hit.value, counts[i]);
          cache.splice(cache.end(), cache, found->second);
          continue;
        }
        auto pending = opts.cache
                           ? std::find_if(pool.begin(), pool.end(),
                                          [&](const Miss &m) { return m.key == k; })
                           : pool.end();
        if (pending != pool.end()) pending->jobs.push_back(jobids[i]);
        else pool.push_back(Miss{std::move(k), input, counts[i], {jobids[i]}});
      }
      submit_selected();
      if (added >= opts.batch * 2) break;
    }

    if (!pool.empty()) {
      for (size_t i = 0; i < pool.size(); ++i) {
        std::copy(pool[i].input.tokens.begin(), pool[i].input.tokens.end(), tokens.begin() + i * 64);
        std::copy(pool[i].input.meta.begin(), pool[i].input.meta.end(), meta.begin() + i * 12);
        std::copy(pool[i].input.ids.begin(), pool[i].input.ids.end(), ids.begin() + i * 256);
      }
      const float *output = network.evaluate(tokens.data(), meta.data(), ids.data(), int(pool.size()));
      const int stride = network.output_stride();
      const bool has_q = network.has_neural_q();
      const int v_off = network.value_offset();
      for (size_t i = 0; i < pool.size(); ++i) {
        const float *row = output + i * stride;
        const float *nq = has_q ? (row + 256) : nullptr;
        const float val = row[v_off];
        store_cache(pool[i].key, row, nq, val, pool[i].legal);
        for (int job : pool[i].jobs) add_selected(job, row, nq, val, pool[i].legal);
      }
      submit_selected();
      return true;
    }
    return added > 0;
  }

public:
  SelfPlayRunner(const Options &o, nc_native::TrtInference &net, const Config &cfg)
      : opts(o), network(net), tablebase(o.syzygy), engine(cfg), rng(o.seed),
        openings(load_openings(o.openings)), tokens(o.batch * 64), meta(o.batch * 12),
        ids(o.batch * 256), counts(o.batch), jobids(o.batch), slots(o.concurrency),
        out_file(o.out, std::ios::out | std::ios::trunc), t_start(Clock::now()) {
    if (!out_file) throw std::runtime_error("Cannot open output JSONL: " + o.out);
    std::shuffle(openings.begin(), openings.end(), rng);
    nc_resize(&engine, opts.concurrency);
    engine.pending_loss_guard = true;
    engine.flush_pending_draws = true;
    selected.reserve(opts.batch * 8);
    policy_buf.reserve(opts.batch * 8 * 256);
    values_buf.reserve(opts.batch * 8);
    if (network.has_neural_q()) q_buf.reserve(opts.batch * 8 * 256);
    for (int i = 0; i < opts.concurrency; ++i) slots[i].slot_idx = i;
  }

  void run() {
    while (completed_games < opts.games) {
      prepare_idle_slots();
      if (completed_games >= opts.games) break;
      const bool progressed = pump_one_step();
      advance_ready_slots();
      if (!progressed) {
        bool recovered = false;
        for (auto &s : slots) {
          if (!s.active) continue;
          if (s.stage == GameSlot::Stage::Idle) {
            recovered = true;
            continue;
          }
          if (engine.trees[s.slot_idx]) {
            auto &t = *engine.trees[s.slot_idx];
            if (!t.inflight) {
              t.pause_after_root = false;
              t.gumbel_root = false;
              s.stage = GameSlot::Stage::Ready;
              recovered = true;
            }
          }
        }
        if (recovered) advance_ready_slots();
        else break;
      }
    }
    const double sec = std::max(1e-3, elapsed_sec(t_start));
    std::cerr << "[selfplay] DONE games=" << completed_games << " pos=" << total_positions
              << " elapsed=" << std::fixed << std::setprecision(1) << sec << "s"
              << " (" << total_positions / sec << " pos/s, " << engine.stats.sims / sec << " sims/s)\n";
  }
};
} // namespace

int main(int argc, char **argv) {
  try {
    const auto opts = parse_args(argc, argv);
    const bool use_nq = opts.neural_q_weight >= 0.f;
    const float eff_beta = (opts.q_prior_beta < 0.f && use_nq) ? 0.f : opts.q_prior_beta;
    nc_native::TrtInference network(opts.plan, opts.batch, true, eff_beta, true, use_nq);
    Config cfg{std::max(opts.full_sims, opts.gumbel_sims), opts.batch, 6, 12, 128,
               opts.cpuct, opts.fpu, 1.5f, 0.75f, use_nq ? opts.neural_q_weight : 2.f};
    SelfPlayRunner runner(opts, network, cfg);
    runner.run();
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "selfplay error: " << e.what() << '\n';
    return 1;
  }
}
