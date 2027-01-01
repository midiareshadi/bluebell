// Runs ODGI's own GPU file, unchanged, on my graph format. This checks that `original` in
// layout.cu is a fair copy. run.sh downloads the file from ODGI's repo at a fixed commit.
// Usage: ./odgi_real graph.bin first_seed last_seed save_dir
#include <chrono>
#include "measure.cuh"

// ODGI waits for the GPU once after setup and once after every iteration.
// This notes the time of each wait, so its kernel is timed without touching its code.
static std::vector<double> waits;
static cudaError_t wait_and_note() {
  const cudaError_t e = cudaDeviceSynchronize();
  waits.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count());
  return e;
}
#include "odgi.hpp"
#include "cuda_runtime_api.h"
#include <curand_kernel.h>
#define cudaDeviceSynchronize wait_and_note
#include "data/odgi/layout.cu"  // ODGI's file
#undef cudaDeviceSynchronize

int main(int argc, char** argv) {
  if (argc < 5) { fprintf(stderr, "usage: %s graph.bin first_seed last_seed save_dir\n", argv[0]); return 1; }
  const Graph g = load_graph(argv[1]);
  const Setup set(g);
  const uint64_t T = g.steps.size();
  const odgi::graph_t graph(g);
  for (int seed = atoi(argv[2]); seed <= atoi(argv[3]); seed++) {
    auto nodes = start_layout(g, seed);
    std::vector<std::atomic<double>> X(2 * nodes.size()), Y(2 * nodes.size());
    for (size_t i = 0; i < nodes.size(); i++) {
      X[2 * i] = nodes[i].coords[0]; Y[2 * i] = nodes[i].coords[1];
      X[2 * i + 1] = nodes[i].coords[2]; Y[2 * i + 1] = nodes[i].coords[3];
    }
    cuda::layout_config_t c{};
    c.iter_max = set.iters; c.min_term_updates = 10 * T;
    c.eta_max = (double)set.space * set.space; c.eps = set.eps;
    c.iter_with_max_learning_rate = 0; c.first_cooling_iteration = set.cooling_from;
    c.theta = set.theta; c.space = set.space; c.space_max = set.space_max;
    c.space_quantization_step = set.quant; c.nthreads = omp_get_max_threads();
    const auto start = nodes;
    waits.clear();
    std::cout.rdbuf(std::cerr.rdbuf());  // keep ODGI's messages out of the results
    cuda::gpu_layout(c, graph, X, Y);
    if ((int)waits.size() != set.iters + 1) { fprintf(stderr, "unexpected number of waits: %zu\n", waits.size()); return 1; }
    for (size_t i = 0; i < nodes.size(); i++) {
      nodes[i].coords[0] = X[2 * i]; nodes[i].coords[1] = Y[2 * i];
      nodes[i].coords[2] = X[2 * i + 1]; nodes[i].coords[3] = Y[2 * i + 1];
    }
    check_finite(nodes, "odgi");
    Step* steps = up(g.steps); Path* paths = up(g.paths); Node *n0 = up(start), *n1 = up(nodes);
    const int per = samples_per_thread(T);
    const Stress before = stress_gpu(steps, paths, n0, T, per), after = stress_gpu(steps, paths, n1, T, per);
    for (void* p : {(void*)steps, (void*)paths, (void*)n0, (void*)n1}) CHECK(cudaFree(p));
    print_row("odgi", seed, waits[set.cooling_from] - waits[0], waits[set.iters] - waits[set.cooling_from], after, before.mean);
    fprintf(stderr, "           first iteration %.3f s, last %.3f s\n", waits[1] - waits[0], waits[set.iters] - waits[set.iters - 1]);
    if (seed == 1) save_layout(std::string(argv[4]) + "/odgi.xy", nodes);
  }
}
