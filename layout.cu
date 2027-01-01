// Times ODGI's GPU layout kernel against my changes, on the same data and settings.
//   original   : ODGI's kernel
//   original32 : the same with 32-bit maths. The idea is not mine: the author of the GPU paper
//                did this in his fork (github.com/tonyjie/odgi, commit 3eb211a, Nov 2025)
//   reuse      : ODGI's kernel without the random read that only picks the path
//   group      : lanes work in groups of 8 on neighbouring steps (group.h)
//   group32    : group with 32-bit maths
//   group32r   : group32 with random numbers kept in registers (idea from ODGI pull request #599).
//                Not run by default: 4% faster on chr20, but stress was higher in every seed
// Only for the question "why is it faster?" (bash run.sh why chr20):
//   size1 ... size32 : group32 with groups of 1, 2, 4, 16 or 32 lanes
//   scattered        : group32, but the 8 lanes of a group read steps far apart. Same work and
//                      same shared random numbers, only the shared cache lines are gone
// The first three kernels are adapted from ODGI, src/cuda/layout.cu (MIT License,
// Copyright (c) 2019 Erik Garrison). Changes: kernel options, how the random numbers are
// started and stored, and device memory in place of managed memory.
// Usage: ./layout graph.bin first_seed last_seed save_dir [variant ...]
//        ./layout header     prints only the column names
#include <chrono>
#include "group.h"
#include "measure.cuh"

constexpr int WARP = 32, BLOCK = 1024;

struct Args {
  uint32_t cooling_from, space, space_max, quant;
  double theta;
  uint64_t total;
  const Step* steps; const Path* paths; Node* nodes; const double* zetas;
};

// One random state per hardware warp slot, stored so that a warp reads whole cache lines.
struct Rng { unsigned d[WARP], w0[WARP], w1[WARP], w2[WARP], w3[WARP], w4[WARP]; };

__device__ inline unsigned slot() {
  unsigned sm, w, n;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  asm volatile("mov.u32 %0, %%warpid;" : "=r"(w));
  asm volatile("mov.u32 %0, %%nwarpid;" : "=r"(n));
  return sm * n + w;
}
__global__ void slots(unsigned* out) {
  unsigned sm, n;
  asm volatile("mov.u32 %0, %%nsmid;" : "=r"(sm));
  asm volatile("mov.u32 %0, %%nwarpid;" : "=r"(n));
  *out = sm * n;
}
__global__ void init_rng(Rng* r, uint64_t seed) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x, w = i / WARP, t = i % WARP;
  uint64_t n = ((seed << 32) + i) * 6;  // every lane gets its own start
  auto next = [&] { return unsigned(mix(n++) >> 32); };
  r[w].d[t] = next(); r[w].w0[t] = next() | 1; r[w].w1[t] = next(); r[w].w2[t] = next(); r[w].w3[t] = next(); r[w].w4[t] = next();
}
__device__ inline unsigned rnd(Rng* s, int t) {  // XORWOW, as in ODGI
  const unsigned x = s->w0[t] ^ (s->w0[t] >> 2);
  s->w0[t] = s->w1[t]; s->w1[t] = s->w2[t]; s->w2[t] = s->w3[t]; s->w3[t] = s->w4[t];
  s->w4[t] = (s->w4[t] ^ (s->w4[t] << 4)) ^ (x ^ (x << 1));
  s->d[t] += 362437;
  return s->w4[t] + s->d[t];
}

// ---- ODGI's kernel ----
template <class R>
__device__ uint32_t odgi_zipf(Rng* s, int t, uint32_t n, R theta, R zeta2, R zetan) {
  R alpha = R(1) / (R(1) - theta), denominator = R(1) - zeta2 / zetan;
  if (denominator == R(0)) denominator = R(1e-9);
  R eta = (R(1) - __powf(R(2) / R(n), R(1) - theta)) / denominator;
  R u = R(1) - (rnd(s, t) * 2.3283064e-10f + 1.16415322e-10f), uz = u * zetan;
  int64_t val = 0;
  if (uz < R(1)) val = 1;
  else if (uz < R(1) + __powf(R(0.5), theta)) val = 2;
  else val = 1 + int64_t(R(n) * __powf(eta * u - eta + R(1), alpha));
  if (val > n) val = n;
  return uint32_t(val);
}

template <class R, bool REUSE>
__global__ void odgi_kernel(int iter, uint32_t, Args a, Rng* rngs, double eta) {
  const int t = threadIdx.x % WARP;
  Rng* s = &rngs[slot()];
  const unsigned coin = rnd(s, t);
  const bool cooling = iter >= (int)a.cooling_from || __shfl_sync(0xffffffffu, coin, 0) % 2 == 0;

  const uint32_t step_idx = rnd(s, t) % a.total;
  const Path p = a.paths[a.steps[step_idx].pidx];
  if (p.step_count < 2) return;
  const Step* el = a.steps + p.first;

  // step_idx is already a uniform step of its path, so a second draw changes nothing.
  const uint32_t s1 = REUSE ? uint32_t(step_idx - p.first) : rnd(s, t) % p.step_count;
  uint32_t s2;
  if (cooling) {
    bool backward; uint32_t jump;
    if ((s1 > 0 && rnd(s, t) % 2 == 0) || s1 == p.step_count - 1) { backward = true; jump = min(a.space, s1); }
    else { backward = false; jump = min(a.space, p.step_count - s1 - 1); }
    uint32_t space = jump;
    if (jump > a.space_max) space = a.space_max + (jump - a.space_max) / a.quant + 1;
    const uint32_t z = odgi_zipf<R>(s, t, jump, a.theta, a.zetas[2], a.zetas[space]);
    s2 = backward ? s1 - z : s1 + z;
  } else {
    do { s2 = rnd(s, t) % p.step_count; } while (s1 == s2);
  }

  const uint32_t n1 = el[s1].node_id, n2 = el[s2].node_id;
  int64_t p1 = el[s1].pos, p2 = el[s2].pos;
  const bool r1 = p1 < 0, r2 = p2 < 0;
  p1 = abs(p1); p2 = abs(p2);
  const uint32_t l1 = a.nodes[n1].seq_length, l2 = a.nodes[n2].seq_length;
  const bool e1 = rnd(s, t) % 2 == 0, e2 = rnd(s, t) % 2 == 0;
  if (e1) p1 += l1;
  if (e2) p2 += l2;
  const int o1 = (e1 ? !r1 : r1) ? 2 : 0, o2 = (e2 ? !r2 : r2) ? 2 : 0;

  R dist = R(p1 > p2 ? p1 - p2 : p2 - p1);
  if (dist < R(1e-9)) dist = R(1e-9);
  R mu = R(eta) * (R(1) / dist);
  if (mu > R(1)) mu = R(1);
  float *x1 = &a.nodes[n1].coords[o1], *x2 = &a.nodes[n2].coords[o2], *y1 = x1 + 1, *y2 = x2 + 1;
  const R vx1 = *x1, vx2 = *x2, vy1 = *y1, vy2 = *y2;
  R dx = vx1 - vx2;
  const R dy = vy1 - vy2;
  if (dx == R(0)) dx = R(1e-9);
  const R mag = sqrt(dx * dx + dy * dy), r = mu * (mag - dist) / R(2) / mag;
  atomicExch(x1, float(vx1 - r * dx)); atomicExch(x2, float(vx2 + r * dx));
  atomicExch(y1, float(vy1 - r * dy)); atomicExch(y2, float(vy2 + r * dy));
}

// ---- The new kernel ----
template <class R, bool REGISTERS, int SIZE = GROUP, bool SCATTERED = false>
__global__ void group_kernel(int iter, uint32_t seed, Args a, Rng* rngs, double eta) {
  constexpr unsigned ALL = 0xffffffffu;
  const int t = threadIdx.x % WARP, lead = t & ~(SIZE - 1);
  Draw d;
  if (REGISTERS) {
    d = draw_from_counter(seed, iter, uint64_t(blockIdx.x) * blockDim.x + threadIdx.x);
  } else {
    Rng* s = &rngs[slot()];
    d.coin = rnd(s, t); d.base = rnd(s, t); d.back = rnd(s, t); d.jump = rnd(s, t); d.flips = rnd(s, t);
  }
  const bool cooling = iter >= (int)a.cooling_from || __shfl_sync(ALL, d.coin, 0) % 2 == 0;
  const uint32_t base = __shfl_sync(ALL, d.base, lead), bits = __shfl_sync(ALL, d.jump, lead);
  const bool back = __shfl_sync(ALL, d.back, lead) & 1;

  const uint64_t apart = SCATTERED ? a.total / SIZE : 1;  // distance between the lanes' steps
  const Pick k = locate(a.steps, a.paths, a.total, base, (t - lead) * apart, back);
  uint32_t jump = 1;
  if (cooling) {
    if (t == lead) jump = zipf<R>(k.room, a.space_max, a.quant, a.theta, a.zetas, bits);
    jump = __shfl_sync(ALL, jump, lead);
  }
  if (k.count < 2) return;
  const uint32_t s2 = second(k, cooling, jump, bits);
  // The top bits are the best random bits.
  const Move m = move<R>(a.steps[k.first + k.s1], a.steps[k.first + s2], a.nodes, d.flips >> 30, eta);
  float *p1 = &a.nodes[m.n1].coords[m.o1], *p2 = &a.nodes[m.n2].coords[m.o2];
  atomicExch(p1, m.x1); atomicExch(p2, m.x2);
  atomicExch(p1 + 1, m.y1); atomicExch(p2 + 1, m.y2);
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "header") { print_header(); return 0; }
  if (argc < 5) { fprintf(stderr, "usage: %s graph.bin first_seed last_seed save_dir [variant ...]\n", argv[0]); return 1; }
  const int from = atoi(argv[2]), to = atoi(argv[3]);
  const std::string dir = argv[4];
  std::vector<std::string> todo(argv + 5, argv + argc);
  if (todo.empty()) todo = {"original", "original32", "reuse", "group", "group32"};
  const Graph g = load_graph(argv[1]);
  const Setup set(g);
  const uint64_t T = g.steps.size(), updates = 10 * T;
  cudaDeviceProp prop; CHECK(cudaGetDeviceProperties(&prop, 0));
  fprintf(stderr, "%s | %zu nodes, %zu paths, %zu steps | %.2f GB on the GPU | %.2f billion updates per iteration\n", prop.name,
          g.len.size(), g.paths.size(), (size_t)T, (T * sizeof(Step) + g.len.size() * sizeof(Node)) / 1e9, updates / 1e9);
  if (T >= (1ull << 32)) { fprintf(stderr, "too many steps for 32-bit random numbers\n"); return 1; }

  unsigned *q, nslots; CHECK(cudaMalloc(&q, 4));
  slots<<<1, 1>>>(q); CHECK(cudaMemcpy(&nslots, q, 4, cudaMemcpyDeviceToHost));
  Rng* rng; CHECK(cudaMalloc(&rng, nslots * sizeof(Rng)));
  Args a{(uint32_t)set.cooling_from, set.space, set.space_max, set.quant, set.theta, T, up(g.steps), up(g.paths), up(start_layout(g, 1)), up(set.zetas)};
  const int per = samples_per_thread(T);

  // The GPU measure must agree with the plain CPU one.
  const uint64_t few = STRESS_UNIT;
  const Stress cpu = stress_cpu(g, start_layout(g, 1), few), gpu = stress_gpu(a.steps, a.paths, a.nodes, T, 1);
  if (std::fabs(cpu.mean / gpu.mean - 1) > 1e-3) { fprintf(stderr, "stress differs: CPU %.6f, GPU %.6f\n", cpu.mean, gpu.mean); return 1; }
  fprintf(stderr, "stress check passed: CPU %.6f, GPU %.6f\n", cpu.mean, gpu.mean);

  for (int seed = from; seed <= to; seed++) {
    const auto first = start_layout(g, seed);
    CHECK(cudaMemcpy(a.nodes, first.data(), first.size() * sizeof(Node), cudaMemcpyHostToDevice));
    const double before = stress_gpu(a.steps, a.paths, a.nodes, T, per).mean;
    for (const auto& v : todo) {
      auto kernel = v == "original" ? odgi_kernel<double, false> : v == "original32" ? odgi_kernel<float, false>
                  : v == "reuse" ? odgi_kernel<double, true> : v == "group" ? group_kernel<double, false>
                  : v == "group32" ? group_kernel<float, false> : v == "group32r" ? group_kernel<float, true>
                  : v == "size1" ? group_kernel<float, false, 1> : v == "size2" ? group_kernel<float, false, 2>
                  : v == "size4" ? group_kernel<float, false, 4> : v == "size16" ? group_kernel<float, false, 16>
                  : v == "size32" ? group_kernel<float, false, 32> : v == "scattered" ? group_kernel<float, false, GROUP, true> : nullptr;
      if (!kernel) { fprintf(stderr, "unknown variant %s\n", v.c_str()); return 1; }
      CHECK(cudaMemcpy(a.nodes, first.data(), first.size() * sizeof(Node), cudaMemcpyHostToDevice));
      init_rng<<<nslots, WARP>>>(rng, seed);
      CHECK(cudaDeviceSynchronize());
      double half[2] = {0, 0};
      for (int it = 0; it < set.iters; it++) {
        const auto t0 = std::chrono::steady_clock::now();
        kernel<<<(unsigned)((updates + BLOCK - 1) / BLOCK), BLOCK>>>(it, seed, a, rng, set.eta[it]);
        CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
        half[it >= set.cooling_from] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      }
      std::vector<Node> out(first.size());
      CHECK(cudaMemcpy(out.data(), a.nodes, out.size() * sizeof(Node), cudaMemcpyDeviceToHost));
      check_finite(out, v);
      print_row(v, seed, half[0], half[1], stress_gpu(a.steps, a.paths, a.nodes, T, per), before);
      if (seed == 1) save_layout(dir + "/" + v + ".xy", out);
    }
  }
}
