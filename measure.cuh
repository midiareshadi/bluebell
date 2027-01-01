// Path stress on the GPU: the same samples as stress_cpu in graph.h, only faster.
#pragma once
#include <cuda_runtime.h>
#include "graph.h"
#define CHECK(e) do { cudaError_t s_ = (e); if (s_ != cudaSuccess) { fprintf(stderr, "CUDA error at line %d: %s\n", __LINE__, cudaGetErrorString(s_)); exit(1); } } while (0)

__global__ void stress_kernel(const Step* steps, const Path* paths, const Node* nodes, uint64_t total, uint64_t chunk, int per_thread, Sums* out) {
  // One launch per chunk of samples.
  const uint64_t id = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  Sums mine[BINS];
  for (int b = 0; b < BINS; b++) mine[b] = Sums{0, 0, 0};
  const uint64_t each = uint64_t(gridDim.x) * blockDim.x * per_thread;
  for (int j = 0; j < per_thread; j++) {
    Sums x;
    const int b = stress_sample(steps, paths, nodes, total, chunk * each + id * per_thread + j, x);
    if (b >= 0) { mine[b].w += x.w; mine[b].abs += x.abs; mine[b].sq += x.sq; }
  }
  for (int b = 0; b < BINS; b++) if (mine[b].w > 0) {
    Sums* o = &out[chunk * BINS + b];
    atomicAdd(&o->w, mine[b].w); atomicAdd(&o->abs, mine[b].abs); atomicAdd(&o->sq, mine[b].sq);
  }
}

// Samples per layout: CHUNKS x 64 blocks x 256 threads x per_thread (4.19 million each).
constexpr uint64_t STRESS_UNIT = uint64_t(CHUNKS) * 64 * 256;
inline Stress stress_gpu(const Step* steps, const Path* paths, const Node* nodes, uint64_t total, int per_thread) {
  Sums* d; CHECK(cudaMalloc(&d, CHUNKS * BINS * sizeof(Sums)));
  CHECK(cudaMemset(d, 0, CHUNKS * BINS * sizeof(Sums)));
  for (int c = 0; c < CHUNKS; c++) stress_kernel<<<64, 256>>>(steps, paths, nodes, total, c, per_thread, d);
  CHECK(cudaGetLastError());
  std::vector<Sums> h(CHUNKS * BINS);
  CHECK(cudaMemcpy(h.data(), d, h.size() * sizeof(Sums), cudaMemcpyDeviceToHost));
  CHECK(cudaFree(d));
  return finish(h);
}
inline int samples_per_thread(uint64_t steps) { return steps > 10000000 ? 240 : 12; }  // 1 billion or 50 million

template <class T> T* up(const std::vector<T>& v) {
  T* p; CHECK(cudaMalloc(&p, v.size() * sizeof(T)));
  CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}
inline void check_finite(const std::vector<Node>& nodes, const std::string& name) {
  for (auto& n : nodes) for (float x : n.coords) if (!std::isfinite(x)) { fprintf(stderr, "%s made a bad coordinate\n", name.c_str()); exit(1); }
}
