// The new sampling, split into small steps that run on the GPU and in the CPU test.
// Lanes work in groups of 8. A group reads 8 neighbouring steps and uses one shared jump,
// so its reads fall on a few cache lines instead of 16 random ones.
#pragma once
#include "graph.h"
constexpr int GROUP = 8;

// Fast 32-bit power, as in ODGI's kernel. Used in both modes.
HD float fpow(double x, double y) {
#ifdef __CUDA_ARCH__
  return __powf(float(x), float(y));
#else
  return std::pow(float(x), float(y));
#endif
}

struct Draw { uint32_t base, back, jump, flips, coin; };  // a lane's random numbers

// Philox4x32-10 (Salmon et al., 2011): random numbers from a counter, with no state in memory.
// Using it here follows ODGI pull request #599 by Shihab-Shahriar.
HD void philox(uint32_t c[4], uint32_t k0, uint32_t k1) {
  for (int i = 0; i < 10; i++) {
    const uint64_t a = uint64_t(0xD2511F53u) * c[0], b = uint64_t(0xCD9E8D57u) * c[2];
    c[0] = uint32_t(b >> 32) ^ c[1] ^ k0; c[1] = uint32_t(b);
    c[2] = uint32_t(a >> 32) ^ c[3] ^ k1; c[3] = uint32_t(a);
    k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
  }
}
HD Draw draw_from_counter(uint32_t seed, uint32_t iter, uint64_t lane_id) {
  uint32_t c[4] = {uint32_t(lane_id), uint32_t(lane_id >> 32), iter, 0};
  philox(c, seed, 0);
  return {c[0], c[2] >> 8, c[1], c[2], c[3]};  // flips uses the top bits of c[2], back uses bit 8
}
struct Pick { uint32_t count, s1, room; uint64_t first; bool back; };

// The lane's first step: `offset` steps after the group's shared random start `base`.
HD Pick locate(const Step* steps, const Path* paths, uint64_t total, uint32_t base, uint64_t offset, bool back) {
  const uint64_t i = (base % total + offset) % total;
  const Path p = paths[steps[i].pidx];
  Pick k{p.step_count, (uint32_t)(i - p.first), 0, p.first, back};
  if (k.s1 == 0) k.back = false;
  if (k.s1 + 1 == k.count) k.back = true;
  k.room = k.back ? k.s1 : k.count - 1 - k.s1;
  return k;
}

// Short jumps are likely, long ones rare (Zipf). Same formula as odgi.
template <class R>
HD uint32_t zipf(uint32_t n, uint32_t space_max, uint32_t quant, double theta, const double* zetas, uint32_t bits) {
  if (n < 2) return 1;
  const uint32_t q = n > space_max ? space_max + (n - space_max) / quant + 1 : n;
  const double zn = zetas[q], z2 = zetas[2];
  const R u = R(1) - (R(bits) + R(1)) * R(2.3283064365386963e-10);  // [0,1)
  const R uz = u * R(zn);
  if (uz < R(1)) return 1;
  const R t = R(theta);
  if (uz < R(1) + R(fpow(0.5, t))) return n < 2 ? n : 2;
  R den = R(1) - R(z2) / R(zn);
  if (den == R(0)) den = R(1e-9);
  const R eta = (R(1) - R(fpow(R(2) / R(n), R(1) - t))) / den;
  const R v = R(1) + R(n) * R(fpow(eta * u - eta + R(1), R(1) / (R(1) - t)));
  return v >= R(n) ? n : (v < R(1) ? 1 : uint32_t(v));
}

HD uint32_t second(const Pick& k, bool cooling, uint32_t jump, uint32_t jump_bits) {
  if (cooling) {
    const uint32_t j = jump < k.room ? jump : k.room;
    return k.back ? k.s1 - j : k.s1 + j;
  }
  const uint32_t o = 1 + uint32_t((uint64_t(jump_bits) * (k.count - 1)) >> 32);  // 1 .. count-1
  return uint32_t((uint64_t(k.s1) + o) % k.count);
}

struct Move { uint32_t n1, n2; int o1, o2; float x1, y1, x2, y2; };

template <class R>
HD Move move(const Step& a, const Step& b, const Node* nodes, uint32_t flips, double eta) {
  Move m;
  m.n1 = a.node_id; m.n2 = b.node_id;
  const Node &A = nodes[m.n1], &B = nodes[m.n2];
  const bool ra = a.pos < 0, rb = b.pos < 0, ea = flips & 1, eb = flips & 2;
  const int64_t pa = (ra ? -a.pos : a.pos) + (ea ? A.seq_length : 0);
  const int64_t pb = (rb ? -b.pos : b.pos) + (eb ? B.seq_length : 0);
  m.o1 = ea != ra ? 2 : 0; m.o2 = eb != rb ? 2 : 0;
  const int64_t gap = pa > pb ? pa - pb : pb - pa;  // whole numbers: exact in both modes
  const R d = gap ? R(gap) : R(1e-9);
  R mu = R(eta) / d;
  if (mu > R(1)) mu = R(1);
  const float ax = A.coords[m.o1], ay = A.coords[m.o1 + 1], bx = B.coords[m.o2], by = B.coords[m.o2 + 1];
  R dx = R(ax) - R(bx);
  const R dy = R(ay) - R(by);
  if (dx == R(0)) dx = R(1e-9);
  const R mag = std::sqrt(dx * dx + dy * dy), r = mu * (mag - d) / R(2) / mag;
  m.x1 = float(R(ax) - r * dx); m.y1 = float(R(ay) - r * dy);
  m.x2 = float(R(bx) + r * dx); m.y2 = float(R(by) + r * dy);
  return m;
}
