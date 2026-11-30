// Metal port of patch_match_cuda.cu / gpu_mat_ref_image.cu. The math follows the
// CUDA kernels line by line; what differs is the execution model:
//  - CUDA walks a whole column in one thread and keeps its state in locals.
//    Here one dispatch handles one row and the column state lives in buffers.
//  - reference colors and bilateral weights are read once per pixel and reused
//    by all hypotheses, instead of a shared-memory image cache.
//  - the random numbers come from a counter-based hash, not from curand.
#pragma once

namespace colmap {
namespace mvs {

static const char* kPatchMatchMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

// KR (window radius) and KS (window step) are preprocessor macros.
constant int KN = (2 * KR) / KS + 1;   // samples per window side
constant int KNUM = KN * KN;
constant int KWIN = 2 * KR + 1;
constant int kPose = 43;

constant bool kGeomTerm [[function_constant(0)]];
constant bool kFilterPhoto [[function_constant(1)]];
constant bool kFilterGeom [[function_constant(2)]];

struct Params {
  float refK[4];
  float refInvK[4];
  int width, height, num_src, row;
  uint seed;
  float perturbation, depth_min, depth_max;
  int num_samples;
  float sigma_spatial, sigma_color, ncc_sigma;
  float min_triangulation_angle, incident_angle_sigma, prev_sel_prob_weight;
  float geom_regularizer, geom_max_cost;
  float filter_min_ncc, filter_min_triangulation_angle;
  int filter_min_num_consistent;
  float filter_geom_max_cost;
  float ncc_norm_factor;
};

constexpr sampler kPoint(coord::pixel, address::clamp_to_border, filter::nearest,
                         border_color::opaque_black);
constexpr sampler kLinear(coord::pixel, address::clamp_to_border, filter::linear,
                          border_color::opaque_black);

inline uint pcg(uint v) {
  uint s = v * 747796405u + 2891336453u;
  uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
struct Rng {
  uint s;
  Rng(uint col, uint row, uint seed) { s = pcg(col + pcg(row + pcg(seed))); }
  // (0, 1], the range of curand_uniform.
  float next() { s = pcg(s); return (float(s >> 8) + 1.0f) * (1.0f / 16777216.0f); }
};

inline float bilateral(float dr, float dc, float c1, float c2, float ss, float sc) {
  const float d2 = dr * dr + dc * dc;
  const float cd = c1 - c2;
  return exp(-d2 / (2.0f * ss * ss) - cd * cd / (2.0f * sc * sc));
}
inline float3 viewRay(constant Params& p, float row, float col) {
  return float3(p.refInvK[0] * col + p.refInvK[1], p.refInvK[2] * row + p.refInvK[3], 1.0f);
}
inline float3 pointAt(constant Params& p, float row, float col, float depth) {
  return depth * viewRay(p, row, col);
}

inline float3 randomNormal(constant Params& p, int row, int col, thread Rng& r) {
  float v1 = 0, v2 = 0, s = 2;
  while (s >= 1.0f) {
    v1 = 2.0f * r.next() - 1.0f;
    v2 = 2.0f * r.next() - 1.0f;
    s = v1 * v1 + v2 * v2;
  }
  const float sn = sqrt(1.0f - s);
  float3 n(2.0f * v1 * sn, 2.0f * v2 * sn, 1.0f - 2.0f * s);
  return dot(n, viewRay(p, row, col)) > 0 ? -n : n;
}
inline float3 perturbNormal(constant Params& p, int row, int col, float perturbation,
                            float3 normal, thread Rng& r) {
  const float3 ray = viewRay(p, row, col);
  for (int trial = 0; trial <= 3; ++trial) {
    const float a1 = (r.next() - 0.5f) * perturbation;
    const float a2 = (r.next() - 0.5f) * perturbation;
    const float a3 = (r.next() - 0.5f) * perturbation;
    const float s1 = sin(a1), s2 = sin(a2), s3 = sin(a3);
    const float c1 = cos(a1), c2 = cos(a2), c3 = cos(a3);
    const float3 q(dot(float3(c2 * c3, -c2 * s3, s2), normal),
                   dot(float3(c1 * s3 + c3 * s1 * s2, c1 * c3 - s1 * s2 * s3, -c2 * s1), normal),
                   dot(float3(s1 * s3 - c1 * c3 * s2, c3 * s1 + c1 * s2 * s3, c1 * c2), normal));
    if (dot(q, ray) < 0.0f) return q * rsqrt(dot(q, q));
    perturbation *= 0.5f;
  }
  return normal;
}
inline float propagateDepth(constant Params& p, float depth1, float3 n1, float row1, float row2) {
  const float x1 = depth1 * (p.refInvK[2] * row1 + p.refInvK[3]);
  const float y1 = depth1;
  const float x2 = x1 + n1.z;
  const float y2 = y1 - n1.y;
  const float x4 = p.refInvK[2] * row2 + p.refInvK[3];
  const float denom = x2 - x1 + x4 * (y1 - y2);
  if (abs(denom) < 1e-5f) return depth1;
  return (y1 * x2 - x1 * y2) / denom;
}
inline void viewingAngles(constant float* S, float3 point, float3 normal,
                          thread float& cosTri, thread float& cosInc) {
  const float3 SX = float3(S[16], S[17], S[18]) - point;
  const float rx = rsqrt(dot(point, point));
  const float sx = rsqrt(dot(SX, SX));
  cosInc = dot(SX, normal) * sx;
  cosTri = -dot(SX, point) * rx * sx;
}
inline void homography(constant Params& p, constant float* S, float row, float col, float depth,
                       float3 normal, thread float* H) {
  constant float* K = S;
  constant float* R = S + 4;
  constant float* T = S + 13;
  const float dist = depth * dot(normal, viewRay(p, row, col));
  const float3 N = normal / dist;
  const float a0 = R[0] + N.x * T[0], a1 = R[1] + N.y * T[0], a2 = R[2] + N.z * T[0];
  const float b0 = R[3] + N.x * T[1], b1 = R[4] + N.y * T[1], b2 = R[5] + N.z * T[1];
  const float c0 = R[6] + N.x * T[2], c1 = R[7] + N.y * T[2], c2 = R[8] + N.z * T[2];
  const float i0 = p.refInvK[0], i1 = p.refInvK[1], i2 = p.refInvK[2], i3 = p.refInvK[3];
  H[0] = i0 * (K[0] * a0 + K[1] * c0);
  H[1] = i2 * (K[0] * a1 + K[1] * c1);
  H[2] = K[0] * a2 + K[1] * c2 + i1 * (K[0] * a0 + K[1] * c0) + i3 * (K[0] * a1 + K[1] * c1);
  H[3] = i0 * (K[2] * b0 + K[3] * c0);
  H[4] = i2 * (K[2] * b1 + K[3] * c1);
  H[5] = K[2] * b2 + K[3] * c2 + i1 * (K[2] * b0 + K[3] * c0) + i3 * (K[2] * b1 + K[3] * c1);
  H[6] = i0 * c0;
  H[7] = i2 * c1;
  H[8] = c2 + i1 * c0 + i3 * c1;
}

struct RefPatch {
  float color[(2 * KR / KS + 1) * (2 * KR / KS + 1)];
  float weight[(2 * KR / KS + 1) * (2 * KR / KS + 1)];
  float weight_sum, sum, squared_sum;
};
inline void readPatch(constant Params& p, texture2d<float> ref, int row, int col, thread RefPatch& q) {
  const float center = ref.sample(kPoint, float2(col + 0.5f, row + 0.5f)).r;
  q.weight_sum = 0;
  int i = 0;
  for (int r = -KR; r <= KR; r += KS) {
    for (int c = -KR; c <= KR; c += KS, ++i) {
      const float v = ref.sample(kPoint, float2(col + c + 0.5f, row + r + 0.5f)).r;
      const float w = bilateral(r, c, center, v, p.sigma_spatial, p.sigma_color);
      q.color[i] = v;
      q.weight[i] = w;
      q.weight_sum += w;
    }
  }
}
inline float photoCost(thread const RefPatch& q, texture2d_array<float> src, int layer,
                       thread const float* H, int row, int col) {
  const int rs = row - KR, cs = col - KR;
  float3 base(H[0] * cs + H[1] * rs + H[2], H[3] * cs + H[4] * rs + H[5],
              H[6] * cs + H[7] * rs + H[8]);
  const float3 dc = float(KS) * float3(H[0], H[3], H[6]);
  const float3 dr = float(KS) * float3(H[1], H[4], H[7]);
  float s = 0, s2 = 0, sr = 0;
  int i = 0;
  for (int r = 0; r < KN; ++r) {
    float3 x = base;
    for (int c = 0; c < KN; ++c, ++i) {
      const float v = src.sample(kLinear, x.xy / x.z + 0.5f, layer).r;
      const float wv = q.weight[i] * v;
      s += wv;
      s2 += wv * v;
      sr += wv * q.color[i];
      x += dc;
    }
    base += dr;
  }
  const float inv = 1.0f / q.weight_sum;
  s *= inv; s2 *= inv; sr *= inv;
  const float vr = q.squared_sum - q.sum * q.sum;
  const float vs = s2 - s * s;
  // Written so that NaN (projection behind the camera) also gives the maximum.
  if (!(vr >= 1e-5f) || !(vs >= 1e-5f)) return 2.0f;
  return max(0.0f, min(2.0f, 1.0f - (sr - q.sum * s) / sqrt(vr * vs)));
}
inline float geomCost(constant Params& p, constant float* S, texture2d_array<float> depths, float row,
                      float col, float depth, int layer, float max_cost) {
  constant float* P = S + 19;
  constant float* Q = S + 31;
  const float3 f = pointAt(p, row, col, depth);
  const float iz = 1.0f / (P[8] * f.x + P[9] * f.y + P[10] * f.z + P[11]);
  float sc = iz * (P[0] * f.x + P[1] * f.y + P[2] * f.z + P[3]);
  float sr = iz * (P[4] * f.x + P[5] * f.y + P[6] * f.z + P[7]);
  const float d = depths.sample(kPoint, float2(sc + 0.5f, sr + 0.5f), layer).r;
  if (d == 0.0f) return max_cost;
  sc *= d; sr *= d;
  const float bx = Q[0] * sc + Q[1] * sr + Q[2] * d + Q[3];
  const float by = Q[4] * sc + Q[5] * sr + Q[6] * d + Q[7];
  const float bz = Q[8] * sc + Q[9] * sr + Q[10] * d + Q[11];
  const float bc = (p.refK[0] * bx + p.refK[1] * bz) / bz;
  const float br = (p.refK[2] * by + p.refK[3] * bz) / bz;
  const float e = sqrt((col - bc) * (col - bc) + (row - br) * (row - br));
  return e < max_cost ? e : max_cost;
}

inline float nccProb(constant Params& p, float cost) {
  return exp(cost * cost * (-0.5f / (p.ncc_sigma * p.ncc_sigma))) * p.ncc_norm_factor;
}
inline float message(constant Params& p, float cost, float prev, bool forward) {
  const float U = 0.5f, N = 0.99999f, C = 1.0f - N;
  const float e = nccProb(p, cost);
  float z0, z1;
  if (forward) {
    z0 = (prev * C + (1.0f - prev) * N) * U;
    z1 = (prev * N + (1.0f - prev) * C) * e;
  } else {
    z0 = prev * e * C + (1.0f - prev) * U * N;
    z1 = prev * e * N + (1.0f - prev) * U * C;
  }
  return z1 / (z0 + z1);
}
inline float selProb(float a, float b, float prev, float w) {
  const float z0 = (1.0f - a) * (1.0f - b), z1 = a * b;
  return w * prev + (1.0f - w) * z1 / (z0 + z1);
}
inline float triProb(constant Params& p, float c) {
  const float m = cos(p.min_triangulation_angle);
  if (c > m) {
    const float s = 1.0f - (1.0f - c) / (1.0f - m);
    return min(1.0f, max(0.0f, 1.0f - s * s));
  }
  return 1.0f;
}
inline float incProb(constant Params& p, float c) {
  const float x = 1.0f - max(0.0f, c);
  return exp(x * x * (-0.5f / (p.incident_angle_sigma * p.incident_angle_sigma)));
}
inline float2 warp(thread const float* H, float x, float y) {
  const float iz = 1.0f / (H[6] * x + H[7] * y + H[8]);
  return float2(H[0] * x + H[1] * y + H[2], H[3] * x + H[4] * y + H[5]) * iz;
}
inline float resolutionProb(thread const float* H, float row, float col) {
  const float2 a = warp(H, col - KR, row - KR), b = warp(H, col - KR, row + KR);
  const float2 c = warp(H, col + KR, row + KR), d = warp(H, col + KR, row - KR);
  const float ref = KWIN * KWIN;
  const float src = abs(0.5f * (a.x * b.y - b.x * a.y - a.x * d.y + b.x * c.y - c.x * b.y +
                                d.x * a.y + c.x * d.y - d.x * c.y));
  return ref > src ? src / ref : ref / src;
}

kernel void filterRef(constant Params& p [[buffer(0)]], device float* sum [[buffer(1)]],
                      device float* squared [[buffer(2)]], texture2d<float> ref [[texture(0)]],
                      uint2 g [[thread_position_in_grid]]) {
  RefPatch q;
  readPatch(p, ref, g.y, g.x, q);
  float s = 0, s2 = 0;
  for (int i = 0; i < KNUM; ++i) {
    s += q.weight[i] * q.color[i];
    s2 += q.weight[i] * q.color[i] * q.color[i];
  }
  sum[g.y * p.width + g.x] = s / q.weight_sum;
  squared[g.y * p.width + g.x] = s2 / q.weight_sum;
}

kernel void initMaps(constant Params& p [[buffer(0)]], device float* depth [[buffer(1)]],
                     device packed_float3* normal [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  Rng r(g.x, g.y, p.seed);
  depth[g.y * p.width + g.x] = r.next() * (p.depth_max - p.depth_min) + p.depth_min;
  normal[g.y * p.width + g.x] = randomNormal(p, g.y, g.x, r);
}

kernel void initialCost(constant Params& p [[buffer(0)]], device float* cost [[buffer(1)]],
                        device const float* depth [[buffer(2)]],
                        device const packed_float3* normal [[buffer(3)]],
                        device const float* sum [[buffer(4)]],
                        device const float* squared [[buffer(5)]],
                        constant float* poses [[buffer(6)]], texture2d<float> ref [[texture(0)]],
                        texture2d_array<float> src [[texture(1)]],
                        uint2 g [[thread_position_in_grid]]) {
  const int row = p.row + g.y, col = g.x;
  const uint k = row * p.width + col;
  RefPatch q;
  readPatch(p, ref, row, col, q);
  q.sum = sum[k];
  q.squared_sum = squared[k];
  for (int i = 0; i < p.num_src; ++i) {
    float H[9];
    homography(p, poses + i * kPose, row, col, depth[k], float3(normal[k]), H);
    cost[k * p.num_src + i] = photoCost(q, src, i, H, row, col);
  }
}

kernel void backwardPass(constant Params& p [[buffer(0)]], device const float* cost [[buffer(1)]],
                         device float* sel [[buffer(2)]], device float* forward [[buffer(3)]],
                         uint2 g [[thread_position_in_grid]]) {
  const int col = g.x, i = g.y;
  float beta = 0.5f;
  for (int row = p.height - 1; row >= 0; --row) {
    const uint k = (uint(row) * p.width + col) * p.num_src + i;
    beta = message(p, cost[k], beta, false);
    sel[k] = beta;
  }
  forward[col * p.num_src + i] = 0.5f;
}

kernel void sweepRow(constant Params& p [[buffer(0)]], device float* cost [[buffer(1)]],
                     device float* depth [[buffer(2)]], device packed_float3* normal [[buffer(3)]],
                     device const float* sum [[buffer(4)]], device const float* squared [[buffer(5)]],
                     constant float* poses [[buffer(6)]], device float* sel [[buffer(7)]],
                     device const float* prevSel [[buffer(8)]], device float* forward [[buffer(9)]],
                     device float* prevDepth [[buffer(10)]],
                     device packed_float3* prevNormal [[buffer(11)]],
                     device uchar* mask [[buffer(12)]], constant int& row [[buffer(13)]],
                     texture2d<float> ref [[texture(0)]], texture2d_array<float> src [[texture(1)]],
                     texture2d_array<float> srcDepth [[texture(2)]], uint gx [[thread_position_in_grid]]) {
  const int col = gx, n = p.num_src;
  const uint k = uint(row) * p.width + col;
  Rng rng(col, row, p.seed);

  RefPatch q;
  readPatch(p, ref, row, col, q);
  q.sum = sum[k];
  q.squared_sum = squared[k];

  const float d0 = depth[k];
  const float3 n0 = normal[k];
  float d1;
  float3 n1;
  if (row == 0) {
    d1 = d0;
    n1 = n0;
  } else {
    d1 = prevDepth[col];
    n1 = prevNormal[col];
  }
  d1 = propagateDepth(p, d1, n1, row - 1, row);
  const float d2 = rng.next() * (2.0f * p.perturbation * d0) + (1.0f - p.perturbation) * d0;
  const float3 n2 = perturbNormal(p, row, col, p.perturbation * M_PI_F, n0, rng);

  float probs[NSRC];
  const float3 point = pointAt(p, row, col, d0);
  float total = 0;
  for (int i = 0; i < n; ++i) {
    constant float* S = poses + i * kPose;
    const float alpha = message(p, cost[k * n + i], forward[col * n + i], true);
    const float s = selProb(alpha, sel[k * n + i], prevSel[k * n + i], p.prev_sel_prob_weight);
    float ct, ci;
    viewingAngles(S, point, n0, ct, ci);
    float H[9];
    homography(p, S, row, col, d0, n0, H);
    probs[i] = s * triProb(p, ct) * incProb(p, ci) * resolutionProb(H, row, col);
    total += probs[i];
  }
  const float invTotal = 1.0f / total;
  float cum = 0;
  for (int i = 0; i < n; ++i) {
    cum += probs[i] * invTotal;
    probs[i] = cum;
  }

  const float D[5] = {d0, d1, d2, d0, d2};
  const float3 N[5] = {n0, n1, n2, n2, n0};
  float costs[5] = {0, 0, 0, 0, 0};
  // Draw all samples first: a source image drawn several times is evaluated
  // once and weighted, which gives the same sums.
  ushort times[NSRC];
  for (int i = 0; i < n; ++i) times[i] = 0;
  for (int s = 0; s < p.num_samples; ++s) {
    const float u = rng.next() - FLT_EPSILON;
    for (int i = 0; i < n; ++i) {
      if (probs[i] > u) {
        ++times[i];
        break;
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    if (times[i] == 0) continue;
    constant float* S = poses + i * kPose;
    const float m = times[i];
    costs[0] += m * cost[k * n + i];
    if (kGeomTerm) costs[0] += m * p.geom_regularizer * geomCost(p, S, srcDepth, row, col, D[0], i, p.geom_max_cost);
    for (int h = 1; h < 5; ++h) {
      float H[9];
      homography(p, S, row, col, D[h], N[h], H);
      costs[h] += m * photoCost(q, src, i, H, row, col);
      if (kGeomTerm) costs[h] += m * p.geom_regularizer * geomCost(p, S, srcDepth, row, col, D[h], i, p.geom_max_cost);
    }
  }
  int best = 0;
  for (int h = 1; h < 5; ++h) {
    if (costs[h] <= costs[best]) best = h;
  }
  const float bd = D[best];
  const float3 bn = N[best];
  depth[k] = bd;
  normal[k] = bn;

  for (int i = 0; i < n; ++i) {
    constant float* S = poses + i * kPose;
    float c = cost[k * n + i];
    if (best != 0) {
      float H[9];
      homography(p, S, row, col, bd, bn, H);
      c = photoCost(q, src, i, H, row, col);
      cost[k * n + i] = c;
    }
    const float alpha = message(p, c, forward[col * n + i], true);
    sel[k * n + i] = selProb(alpha, sel[k * n + i], prevSel[k * n + i], p.prev_sel_prob_weight);
    forward[col * n + i] = alpha;
  }

  if (kFilterPhoto || kFilterGeom) {
    int consistent = 0;
    const float3 bp = pointAt(p, row, col, bd);
    const float minProb = nccProb(p, 1.0f - p.filter_min_ncc);
    const float minCos = cos(p.filter_min_triangulation_angle);
    for (int i = 0; i < n; ++i) {
      constant float* S = poses + i * kPose;
      mask[k * n + i] = 0;
      float ct, ci;
      viewingAngles(S, bp, bn, ct, ci);
      if (ct > minCos || ci <= 0.0f) continue;
      if (kFilterPhoto && !(sel[k * n + i] >= minProb)) continue;
      if (kFilterGeom && !(geomCost(p, S, srcDepth, row, col, bd, i, p.geom_max_cost) <= p.filter_geom_max_cost)) continue;
      mask[k * n + i] = 1;
      ++consistent;
    }
    if (consistent < p.filter_min_num_consistent) {
      depth[k] = 0;
      normal[k] = float3(0);
      for (int i = 0; i < n; ++i) mask[k * n + i] = 0;
    }
  }
  prevDepth[col] = bd;
  prevNormal[col] = bn;
}

struct RotateParams { int width, height, channels, rotate_normal; };
// Counter-clockwise by 90 degrees: out(width - 1 - col, row) = in(row, col).
kernel void rotateFloat(constant RotateParams& p [[buffer(0)]], device const float* in [[buffer(1)]],
                        device float* out [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  const uint a = (g.y * p.width + g.x) * p.channels;
  const uint b = ((p.width - 1 - g.x) * p.height + g.y) * p.channels;
  if (p.rotate_normal) {
    out[b] = in[a + 1];
    out[b + 1] = -in[a];
    out[b + 2] = in[a + 2];
  } else {
    for (int c = 0; c < p.channels; ++c) out[b + c] = in[a + c];
  }
}
kernel void rotateByte(constant RotateParams& p [[buffer(0)]], device const uchar* in [[buffer(1)]],
                       device uchar* out [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  const uint a = (g.y * p.width + g.x) * p.channels;
  const uint b = ((p.width - 1 - g.x) * p.height + g.y) * p.channels;
  for (int c = 0; c < p.channels; ++c) out[b + c] = in[a + c];
}
kernel void rotateTexture(texture2d<float> in [[texture(0)]],
                          texture2d<float, access::write> out [[texture(1)]],
                          uint2 g [[thread_position_in_grid]]) {
  out.write(in.read(g), uint2(g.y, in.get_width() - 1 - g.x));
}
)METAL";

}  // namespace mvs
}  // namespace colmap
