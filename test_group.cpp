// CPU check, no GPU needed: does the new sampling reach a good layout?
// Usage: ./test_group graph.bin [save_dir]
#include "group.h"

enum Kind { SINGLE, GROUPED, REGISTERS };  // SINGLE: every lane on its own, as in ODGI

template <class R> std::vector<Node> run(const Graph& g, const Setup& s, unsigned seed, Kind kind) {
  std::mt19937 rng(seed);
  auto nodes = start_layout(g, seed);
  const uint64_t T = g.steps.size();
  const int size = kind == SINGLE ? 1 : GROUP;
  for (int it = 0; it < s.iters; it++)
    for (uint64_t w = 0; w < (10 * T + 31) / 32; w++) {
      Draw d[32]; Move m[32]; int n = 0; uint32_t jump = 1;
      for (int t = 0; t < 32; t++)
        d[t] = kind == REGISTERS ? draw_from_counter(seed, it, w * 32 + t)
                                 : Draw{(uint32_t)rng(), (uint32_t)rng(), (uint32_t)rng(), (uint32_t)rng(), (uint32_t)rng()};
      const bool cooling = it >= s.cooling_from || d[0].coin % 2 == 0;
      for (int t = 0; t < 32; t++) {
        const Draw& lead = d[t - t % size];
        const Pick k = locate(g.steps.data(), g.paths.data(), T, lead.base, t % size, lead.back & 1);
        if (t % size == 0) jump = zipf<R>(k.room, s.space_max, s.quant, s.theta, s.zetas.data(), lead.jump);
        if (k.count < 2) continue;
        const uint32_t s2 = second(k, cooling, jump, lead.jump);
        if (s2 >= k.count || s2 == k.s1) { fprintf(stderr, "bad pair\n"); exit(1); }
        m[n++] = move<R>(g.steps[k.first + k.s1], g.steps[k.first + s2], nodes.data(), d[t].flips >> 30, s.eta[it]);
      }
      for (int i = 0; i < n; i++) {
        nodes[m[i].n1].coords[m[i].o1] = m[i].x1; nodes[m[i].n2].coords[m[i].o2] = m[i].x2;
        nodes[m[i].n1].coords[m[i].o1 + 1] = m[i].y1; nodes[m[i].n2].coords[m[i].o2 + 1] = m[i].y2;
      }
    }
  return nodes;
}

int main(int argc, char** argv) {
  uint32_t c[4] = {0, 0, 0, 0};
  philox(c, 0, 0);  // published test value
  if (c[0] != 0x6627e8d5 || c[1] != 0xe169c58d || c[2] != 0xbc57ac4c || c[3] != 0x9b00dbd8) { fprintf(stderr, "philox is wrong\n"); return 1; }
  const Graph g = load_graph(argv[1]);
  const Setup s(g);
  const uint64_t q = 10000000;
  printf("start stress %.4f\n", stress_cpu(g, start_layout(g, 1), q).mean);
  for (unsigned seed : {1, 2, 3}) {
    const auto a = run<double>(g, s, seed, SINGLE), b = run<double>(g, s, seed, GROUPED), d = run<float>(g, s, seed, GROUPED), e = run<float>(g, s, seed, REGISTERS);
    printf("seed %u: single %.4f, group %.4f, group32 %.4f, group32r %.4f\n", seed, stress_cpu(g, a, q).mean, stress_cpu(g, b, q).mean, stress_cpu(g, d, q).mean, stress_cpu(g, e, q).mean);
    if (argc > 2 && seed == 1) {
      const std::string dir = argv[2];
      save_layout(dir + "/original.xy", a); save_layout(dir + "/group.xy", b); save_layout(dir + "/group32r.xy", e);
    }
  }
}
