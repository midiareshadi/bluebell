// Turns a GFA graph (text, from stdin) into the binary file that layout reads.
// Usage: zcat graph.gfa.gz | ./convert graph.bin
#include <unordered_map>
#include "graph.h"

static int next() {
  static std::vector<char> buf(1 << 24); static size_t n = 0, i = 0;
  if (i == n) { n = fread(buf.data(), 1, buf.size(), stdin); i = 0; if (!n) return -1; }
  return (unsigned char)buf[i++];
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: zcat graph.gfa.gz | %s graph.bin\n", argv[0]); return 1; }
  std::vector<std::pair<uint32_t, int32_t>> seg;  // node name, length
  Graph g;
  int c;
  auto skip = [&] { while (c != '\n' && c != -1) c = next(); };
  auto need = [&](bool ok, const char* why) { if (!ok) { fprintf(stderr, "cannot read this GFA: %s\n", why); exit(1); } };
  auto number = [&] {
    uint64_t v = 0; int digits = 0;
    while (c >= '0' && c <= '9') { v = v * 10 + (c - '0'); c = next(); digits++; }
    need(digits && v < (1ull << 32), "node names must be numbers");
    return (uint32_t)v;
  };
  while ((c = next()) != -1) {
    if (c == 'S') {
      c = next(); c = next();
      const uint32_t id = number();
      need(c == '\t', "bad S line");
      int32_t n = 0;
      while ((c = next()) != '\t' && c != '\n' && c != -1) n++;
      seg.push_back({id, n});
    } else if (c == 'P') {
      c = next();
      while ((c = next()) != '\t') need(c != -1 && c != '\n', "bad P line");
      const uint64_t first = g.steps.size();
      c = next();
      while (c != '\t' && c != '\n' && c != -1) {
        const uint32_t id = number();
        need(c == '+' || c == '-', "bad P line");
        g.steps.push_back({(uint32_t)g.paths.size(), id, c == '-' ? -1 : 1});
        if ((c = next()) == ',') c = next();
      }
      if (g.steps.size() > first) g.paths.push_back({(uint32_t)(g.steps.size() - first), first});
    } else {
      need(c != 'W', "it has W lines; only P lines are supported");
    }
    skip();
  }
  need(!seg.empty() && !g.steps.empty(), "no nodes or no paths found");
  // Number the nodes 0..N-1 in the order of their names, as odgi does.
  std::sort(seg.begin(), seg.end());
  const uint32_t lo = seg.front().first, hi = seg.back().first;
  const bool dense = hi - lo + 1 == seg.size();
  std::unordered_map<uint32_t, uint32_t> index;
  for (uint32_t i = 0; i < seg.size(); i++) { g.len.push_back(seg[i].second); if (!dense) index[seg[i].first] = i; }
  int64_t pos = 1; uint32_t path = ~0u;
  for (auto& s : g.steps) {
    if (s.pidx != path) { path = s.pidx; pos = 1; }
    if (dense) { need(s.node_id >= lo && s.node_id <= hi, "path uses an unknown node"); s.node_id -= lo; }
    else { auto it = index.find(s.node_id); need(it != index.end(), "path uses an unknown node"); s.node_id = it->second; }
    s.pos = s.pos < 0 ? -pos : pos;
    pos += g.len[s.node_id];
  }
  std::ofstream f(argv[1], std::ios::binary);
  const uint64_t h[3] = {g.len.size(), g.paths.size(), g.steps.size()};
  f.write((char*)h, sizeof h);
  f.write((char*)g.len.data(), h[0] * sizeof(int32_t));
  f.write((char*)g.paths.data(), h[1] * sizeof(Path));
  f.write((char*)g.steps.data(), h[2] * sizeof(Step));
  f.close();
  need(f.good(), "could not write the output file (disk full?)");
  fprintf(stderr, "%s: %zu nodes, %zu paths, %zu steps, %.2f GB for the GPU\n", argv[1], g.len.size(), g.paths.size(), g.steps.size(),
          (g.steps.size() * sizeof(Step) + g.len.size() * sizeof(Node)) / 1e9);
}
