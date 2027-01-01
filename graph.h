// The graph as odgi's GPU code stores it, plus the shared setup and quality measure.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#ifdef __CUDACC__
#define HD __host__ __device__ inline
#else
#define HD inline
#endif

struct alignas(8) Node { float coords[4]; int32_t seq_length; };       // x,y of both ends
struct alignas(8) Step { uint32_t pidx, node_id; int64_t pos; };       // pos < 0: reversed
struct Path { uint32_t step_count; uint64_t first; };

struct Graph {
  std::vector<int32_t> len;
  std::vector<Path> paths;
  std::vector<Step> steps;
};

inline Graph load_graph(const char* file) {
  Graph g;
  std::ifstream f(file, std::ios::binary);
  uint64_t h[3];
  if (!f.read((char*)h, sizeof h)) { fprintf(stderr, "cannot read %s\n", file); exit(1); }
  g.len.resize(h[0]); g.paths.resize(h[1]); g.steps.resize(h[2]);
  f.read((char*)g.len.data(), h[0] * sizeof(int32_t));
  f.read((char*)g.paths.data(), h[1] * sizeof(Path));
  if (!f.read((char*)g.steps.data(), h[2] * sizeof(Step))) { fprintf(stderr, "%s is cut short\n", file); exit(1); }
  return g;
}

// odgi's default settings (layout_main.cpp).
struct Setup {
  int iters = 30, cooling_from = 15;
  double theta = 0.99, eps = 0.01;
  uint32_t space = 0, space_max = 1000, quant = 100;
  std::vector<double> eta, zetas;
  explicit Setup(const Graph& g) {
    for (auto& p : g.paths) space = std::max(space, p.step_count);
    const double eta_max = (double)space * space, lambda = std::log(eta_max / eps) / (iters - 1);
    for (int i = 0; i < iters; i++) eta.push_back(eta_max * std::exp(-lambda * i));
    space_max = std::min(space_max, space);
    zetas.assign((space <= space_max ? space : space_max + (space - space_max) / quant + 1) + 3, 0.0);
    double z = 0;
    for (uint64_t i = 1; i <= space; i++) {
      z += std::pow(1.0 / i, theta);
      if (i <= space_max) zetas[i] = z;
      if (i >= space_max && (i - space_max) % quant == 0) zetas[space_max + 1 + (i - space_max) / quant] = z;
    }
  }
};

// Starting layout: x follows the sequence, y is random (odgi's default).
inline std::vector<Node> start_layout(const Graph& g, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> noise(0, std::sqrt(2.0 * g.len.size()));
  std::vector<Node> n(g.len.size());
  double x = 0;
  for (size_t i = 0; i < n.size(); i++) {
    n[i].coords[0] = x; n[i].coords[1] = noise(rng);
    x += g.len[i];
    n[i].coords[2] = x; n[i].coords[3] = noise(rng);
    n[i].seq_length = g.len[i];
  }
  return n;
}

// ---- Path stress ----
// Mean of ((layout distance - path distance) / path distance)^2 over random pairs of one path.
// A few close pairs have huge errors, so plain random sampling is very noisy. Half of the
// samples here favour close pairs, and each sample is weighted by how much too often it was
// picked, so the expected value stays the same. Sample number q always gives the same pair,
// on the CPU and on the GPU, so every layout is measured on the same pairs.
constexpr int BINS = 8, CHUNKS = 256;  // bins: path distance below 100, 1k, 10k, ... 100M, more
struct Sums { double w, abs, sq; };     // weight, weighted |error|, weighted error^2

HD uint64_t mix(uint64_t z) {  // splitmix64
  z += 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

HD int stress_sample(const Step* steps, const Path* paths, const Node* nodes, uint64_t total, uint64_t q, Sums& out) {
  const uint64_t r0 = mix(3 * q), bits = mix(3 * q + 1);
  const double u = (mix(3 * q + 2) >> 11) * 0x1p-53;
  const uint64_t i = r0 % total;
  const Step a = steps[i];
  const Path p = paths[a.pidx];
  const int64_t n = p.step_count, s1 = i - p.first;
  if (n < 2) return -1;
  const double ln = log((double)n);
  int64_t s2;
  if (bits & 4) {
    s2 = int64_t(u * (n - 1));
    if (s2 >= s1) s2++;
  } else {
    int64_t k = int64_t(exp(u * ln));
    if (k < 1) k = 1;
    if (k > n - 1) k = n - 1;
    s2 = bits & 8 ? s1 + k : s1 - k;
    if (s2 < 0 || s2 >= n) return -1;
  }
  const double k = double(s2 > s1 ? s2 - s1 : s1 - s2), even = 1.0 / (n - 1);
  const double w = even / (0.5 * even + 0.25 * log((k + 1) / k) / ln);
  const Step b = steps[p.first + s2];
  const Node &A = nodes[a.node_id], &B = nodes[b.node_id];
  const bool ea = bits & 1, eb = bits & 2, ra = a.pos < 0, rb = b.pos < 0;
  const int64_t pa = (ra ? -a.pos : a.pos) + (ea ? A.seq_length : 0), pb = (rb ? -b.pos : b.pos) + (eb ? B.seq_length : 0);
  const int64_t gap = pa > pb ? pa - pb : pb - pa;
  if (gap < 1) return -1;
  const int oa = ea != ra ? 2 : 0, ob = eb != rb ? 2 : 0;
  const double dx = (double)A.coords[oa] - B.coords[ob], dy = (double)A.coords[oa + 1] - B.coords[ob + 1];
  const double e = (sqrt(dx * dx + dy * dy) - gap) / gap;
  out.w = w; out.abs = w * (e < 0 ? -e : e); out.sq = w * e * e;
  int bin = 0;
  for (int64_t top = 100; bin < BINS - 1 && gap >= top; top *= 10) bin++;
  return bin;
}

struct Stress { double mean, error, abs[BINS], sq[BINS]; };  // error: one standard error

// s holds CHUNKS x BINS sums. The spread between chunks gives the error.
inline Stress finish(const std::vector<Sums>& s) {
  Stress r{};
  double w = 0, t = 0, v = 0, cw[CHUNKS] = {}, ct[CHUNKS] = {};
  for (int b = 0; b < BINS; b++) {
    double bw = 0, ba = 0, bs = 0;
    for (int c = 0; c < CHUNKS; c++) {
      const Sums& x = s[c * BINS + b];
      bw += x.w; ba += x.abs; bs += x.sq; cw[c] += x.w; ct[c] += x.sq;
    }
    r.abs[b] = bw ? ba / bw : 0; r.sq[b] = bw ? bs / bw : 0;
    w += bw; t += bs;
  }
  r.mean = t / w;
  for (int c = 0; c < CHUNKS; c++) v += std::pow(ct[c] - r.mean * cw[c], 2);
  r.error = std::sqrt(v) / w;
  return r;
}

inline Stress stress_cpu(const Graph& g, const std::vector<Node>& nodes, uint64_t samples) {
  std::vector<Sums> s(CHUNKS * BINS, Sums{0, 0, 0});
  const uint64_t each = samples / CHUNKS;
#pragma omp parallel for schedule(dynamic)
  for (int c = 0; c < CHUNKS; c++) {
    Sums mine[BINS] = {};
    for (uint64_t q = c * each; q < (c + 1) * each; q++) {
      Sums x;
      const int b = stress_sample(g.steps.data(), g.paths.data(), nodes.data(), g.steps.size(), q, x);
      if (b >= 0) { mine[b].w += x.w; mine[b].abs += x.abs; mine[b].sq += x.sq; }
    }
    for (int b = 0; b < BINS; b++) s[c * BINS + b] = mine[b];
  }
  return finish(s);
}

// ---- Output shared by both programs ----
inline void print_header() {
  printf("variant,seed,seconds,first_half_s,second_half_s,stress,stress_error,start_stress");
  for (int b = 0; b < BINS; b++) printf(",abs%d", b);
  for (int b = 0; b < BINS; b++) printf(",sq%d", b);
  printf("\n"); fflush(stdout);
}
inline void print_row(const std::string& v, int seed, double t1, double t2, const Stress& e, double start) {
  printf("%s,%d,%.4f,%.4f,%.4f,%.6f,%.6f,%.6f", v.c_str(), seed, t1 + t2, t1, t2, e.mean, e.error, start);
  for (double x : e.abs) printf(",%.5e", x);
  for (double x : e.sq) printf(",%.5e", x);
  printf("\n"); fflush(stdout);
  fprintf(stderr, "%-10s seed %d: %8.3f s, stress %.4f +/- %.4f\n", v.c_str(), seed, t1 + t2, e.mean, e.error);
}
inline void save_layout(const std::string& file, const std::vector<Node>& nodes) {
  std::ofstream f(file, std::ios::binary);
  for (auto& n : nodes) f.write((const char*)n.coords, sizeof n.coords);
  if (!f) fprintf(stderr, "could not save %s\n", file.c_str());
}
