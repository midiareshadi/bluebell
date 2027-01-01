// The small part of ODGI's graph class that its GPU file uses, backed by the graph in graph.h.
// With this, odgi_real.cu can compile ODGI's src/cuda/layout.cu without changing it.
#pragma once
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <iostream>
#include <vector>
#include "../graph.h"
using namespace std;

namespace handlegraph { struct handle_t { uint32_t node; bool reverse; }; }
namespace odgi {
using handlegraph::handle_t;
struct path_handle_t { uint32_t i; };
struct step_handle_t { uint64_t i; };

class graph_t {
  const Graph& g;
 public:
  explicit graph_t(const Graph& graph) : g(graph) {}
  uint64_t get_node_count() const { return g.len.size(); }
  uint64_t min_node_id() const { return 1; }
  uint64_t max_node_id() const { return g.len.size(); }
  handle_t get_handle(uint64_t id, bool reverse) const { return {uint32_t(id - 1), reverse}; }
  uint64_t get_id(const handle_t& h) const { return uint64_t(h.node) + 1; }
  bool get_is_reverse(const handle_t& h) const { return h.reverse; }
  uint64_t get_length(const handle_t& h) const { return g.len[h.node]; }
  uint64_t get_path_count() const { return g.paths.size(); }
  uint64_t get_step_count(const path_handle_t& p) const { return g.paths[p.i].step_count; }
  step_handle_t path_begin(const path_handle_t& p) const { return {g.paths[p.i].first}; }
  handle_t get_handle_of_step(const step_handle_t& s) const { return {g.steps[s.i].node_id, g.steps[s.i].pos < 0}; }
  bool has_next_step(const step_handle_t& s) const { return s.i + 1 < g.steps.size() && g.steps[s.i + 1].pidx == g.steps[s.i].pidx; }
  step_handle_t get_next_step(const step_handle_t& s) const { return {s.i + 1}; }
  void for_each_path_handle(const std::function<void(const path_handle_t&)>& f) const {
    for (uint32_t i = 0; i < g.paths.size(); i++) f(path_handle_t{i});
  }
};
}  // namespace odgi
