#include "colmap/feature/sift_extract_metal.h"

#include "colmap/util/logging.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

namespace colmap {
namespace {

const char* kSource = R"METAL(
#include <metal_stdlib>
using namespace metal;
struct Conv { int width, height, radius, vertical; };
// Separable convolution, borders padded by continuity.
kernel void convolve(constant Conv& p [[buffer(0)]], device const float* in [[buffer(1)]],
                     device float* out [[buffer(2)]], constant float* f [[buffer(3)]],
                     uint2 g [[thread_position_in_grid]]) {
  const int x = g.x, y = g.y;
  float s = 0;
  if (p.vertical) {
    for (int k = -p.radius; k <= p.radius; ++k) s += f[k + p.radius] * in[clamp(y + k, 0, p.height - 1) * p.width + x];
  } else {
    for (int k = -p.radius; k <= p.radius; ++k) s += f[k + p.radius] * in[y * p.width + clamp(x + k, 0, p.width - 1)];
  }
  out[y * p.width + x] = s;
}
kernel void downsample(constant Conv& p [[buffer(0)]], device const float* in [[buffer(1)]],
                       device float* out [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  // p.width: input width, p.radius: output width.
  out[g.y * p.radius + g.x] = in[2 * g.y * p.width + 2 * g.x];
}
struct Extrema { int width, height; uint capacity; float threshold; int level; };
struct Candidate { int x, y, s; };
kernel void extrema(constant Extrema& p [[buffer(0)]], device const float* a [[buffer(1)]],
                    device const float* b [[buffer(2)]], device const float* c [[buffer(3)]],
                    device const float* d [[buffer(4)]], device atomic_uint* count [[buffer(5)]],
                    device Candidate* out [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
  // Gaussian levels s - 1 ... s + 2 hold the DoG levels s - 1, s, s + 1.
  const int w = p.width;
  const int i = (g.y + 1) * w + g.x + 1;
  const float v = c[i] - b[i];
  if (!(abs(v) >= p.threshold)) return;
  const bool positive = v > 0;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      const int j = i + dy * w + dx;
      const float lo = b[j] - a[j], mid = c[j] - b[j], hi = d[j] - c[j];
      if (positive) {
        if (!(v > lo) || !(v > hi) || ((dx != 0 || dy != 0) && !(v > mid))) return;
      } else {
        if (!(v < lo) || !(v < hi) || ((dx != 0 || dy != 0) && !(v < mid))) return;
      }
    }
  }
  const uint n = atomic_fetch_add_explicit(count, 1, memory_order_relaxed);
  if (n < p.capacity) {
    Candidate q;
    q.x = g.x + 1;
    q.y = g.y + 1;
    q.s = p.level;
    out[n] = q;
  }
}

inline float mod2pi(float x) {
  const float t = 2 * M_PI_F;
  while (x > t) x -= t;
  while (x < 0) x += t;
  return x;
}
inline float fastAtan2(float y, float x) {
  const float ay = abs(y) + 1.19209290e-07f;
  float r, a;
  if (x >= 0) {
    r = (x - ay) / (x + ay);
    a = M_PI_F / 4;
  } else {
    r = (x + ay) / (ay - x);
    a = 3 * M_PI_F / 4;
  }
  a += (0.1821f * r * r - 0.9675f) * r;
  return y < 0 ? -a : a;
}
struct Octave { int width, height, level; uint first; };
inline float2 gradient(constant Octave& p, device const float* g, int x, int y) {
  device const float* q = g + y * p.width + x;
  const float gx = x == 0 ? q[1] - q[0] : x == p.width - 1 ? q[0] - q[-1] : 0.5f * (q[1] - q[-1]);
  const float gy = y == 0 ? q[p.width] - q[0]
                          : y == p.height - 1 ? q[0] - q[-p.width] : 0.5f * (q[p.width] - q[-p.width]);
  return float2(sqrt(gx * gx + gy * gy), mod2pi(fastAtan2(gy, gx) + 2 * M_PI_F));
}
struct Keypoint { float x, y, sigma, angle; };   // in octave coordinates
struct Angles { int num; float angle[4]; };

kernel void orientations(constant Octave& p [[buffer(0)]], device const float* img [[buffer(1)]],
                         device const Keypoint* keys [[buffer(2)]], device Angles* out [[buffer(3)]],
                         uint id [[thread_position_in_grid]]) {
  const Keypoint k = keys[p.first + id];
  Angles r;
  r.num = 0;
  for (int i = 0; i < 4; ++i) r.angle[i] = 0;
  const int xi = int(k.x + 0.5f), yi = int(k.y + 0.5f);
  if (xi < 0 || xi > p.width - 1 || yi < 0 || yi > p.height - 1) {
    out[p.first + id] = r;
    return;
  }
  const float sw = 1.5f * k.sigma;
  const int W = max(int(floor(3.0f * sw)), 1);
  float h[36];
  for (int i = 0; i < 36; ++i) h[i] = 0;
  for (int ys = max(-W, -yi); ys <= min(W, p.height - 1 - yi); ++ys) {
    for (int xs = max(-W, -xi); xs <= min(W, p.width - 1 - xi); ++xs) {
      const float dx = float(xi + xs) - k.x, dy = float(yi + ys) - k.y;
      const float r2 = dx * dx + dy * dy;
      if (r2 >= W * W + 0.6f) continue;
      const float2 g = gradient(p, img, xi + xs, yi + ys);
      const float fbin = 36.0f * g.y / (2 * M_PI_F);
      const float wm = exp(-r2 / (2 * sw * sw)) * g.x;
#if BILINEAR
      const int bin = int(floor(fbin - 0.5f));
      const float rb = fbin - bin - 0.5f;
      h[(bin + 36) % 36] += (1 - rb) * wm;
      h[(bin + 1) % 36] += rb * wm;
#else
      h[int(floor(fbin)) % 36] += wm;
#endif
    }
  }
  for (int iter = 0; iter < 6; ++iter) {
    float prev = h[35];
    const float first = h[0];
    for (int i = 0; i < 35; ++i) {
      const float n = (prev + h[i] + h[i + 1]) / 3.0f;
      prev = h[i];
      h[i] = n;
    }
    h[35] = (prev + h[35] + first) / 3.0f;
  }
  float m = 0;
  for (int i = 0; i < 36; ++i) m = max(m, h[i]);
  for (int i = 0; i < 36 && r.num < 4; ++i) {
    const float h0 = h[i], hm = h[(i + 35) % 36], hp = h[(i + 1) % 36];
    if (h0 > 0.8f * m && h0 > hm && h0 > hp) {
      const float di = -0.5f * (hp - hm) / (hp + hm - 2 * h0);
      r.angle[r.num++] = 2 * M_PI_F * (i + di + 0.5f) / 36.0f;
    }
  }
  out[p.first + id] = r;
}

kernel void describe(constant Octave& p [[buffer(0)]], device const float* img [[buffer(1)]],
                     device const Keypoint* keys [[buffer(2)]], device float* out [[buffer(3)]],
                     uint id [[thread_position_in_grid]]) {
  const Keypoint k = keys[p.first + id];
  device float* res = out + (p.first + id) * 128;
  float d[128];
  for (int i = 0; i < 128; ++i) d[i] = 0;
  const int xi = int(k.x + 0.5f), yi = int(k.y + 0.5f);
  if (xi >= 0 && xi < p.width && yi >= 0 && yi < p.height - 1) {
    const float st = sin(k.angle), ct = cos(k.angle);
    const float SBP = 3.0f * k.sigma;
    const int W = int(floor(sqrt(2.0f) * SBP * 5.0f / 2.0f + 0.5f));
    for (int dyi = max(-W, 1 - yi); dyi <= min(W, p.height - yi - 2); ++dyi) {
      for (int dxi = max(-W, 1 - xi); dxi <= min(W, p.width - xi - 2); ++dxi) {
        const float dx = xi + dxi - k.x, dy = yi + dyi - k.y;
        const float nx = (ct * dx + st * dy) / SBP, ny = (-st * dx + ct * dy) / SBP;
        const int bx = int(floor(nx - 0.5f)), by = int(floor(ny - 0.5f));
        if (bx < -3 || bx > 1 || by < -3 || by > 1) continue;
        const float2 g = gradient(p, img, xi + dxi, yi + dyi);
        const float nt = 8.0f * mod2pi(g.y - k.angle) / (2 * M_PI_F);
        const int bt = int(floor(nt));
        const float rx = nx - (bx + 0.5f), ry = ny - (by + 0.5f), rt = nt - bt;
        const float wm = exp(-(nx * nx + ny * ny) / 8.0f) * g.x;
        for (int a = 0; a < 2; ++a) {
          for (int b = 0; b < 2; ++b) {
            const int cx = bx + a, cy = by + b;
            if (cx < -2 || cx >= 2 || cy < -2 || cy >= 2) continue;
            const float w = wm * abs(1 - a - rx) * abs(1 - b - ry);
            const int base = (cy + 2) * 32 + (cx + 2) * 8;
            d[base + bt % 8] += w * (1 - rt);
            d[base + (bt + 1) % 8] += w * rt;
          }
        }
      }
    }
  }
  for (int pass = 0; pass < 2; ++pass) {
    float n = 0;
    for (int i = 0; i < 128; ++i) n += d[i] * d[i];
    n = sqrt(n) + 1.19209290e-07f;
    for (int i = 0; i < 128; ++i) d[i] = pass == 0 ? min(d[i] / n, 0.2f) : d[i] / n;
  }
  for (int i = 0; i < 128; ++i) res[i] = d[i];
}
)METAL";

struct ConvParams { int width, height, radius, vertical; };
struct ExtremaParams { int width, height; uint32_t capacity; float threshold; int level; };
struct Candidate { int x, y, s; };
struct OctaveParams { int width, height, level; uint32_t first; };
struct GpuKeypoint { float x, y, sigma, angle; };
struct Angles { int num; float angle[4]; };
struct Keypoint { int s; double x, y, sigma; };  // octave coordinates

constexpr uint32_t kCapacity = 1 << 20;

}  // namespace

struct SiftMetalExtractor::Impl {
  Options o;
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue;
  id<MTLComputePipelineState> convolve, downsample, extrema, orient, describe;
  int width = 0, height = 0;
  std::vector<id<MTLBuffer>> levels;  // Gaussian levels s_min ... s_max
  id<MTLBuffer> temp, base, count, candidates;

  explicit Impl(const Options& options) : o(options) {
    THROW_CHECK(device != nil) << "No Metal device";
    queue = [device newCommandQueue];
    MTLCompileOptions* c = [[MTLCompileOptions alloc] init];
    // VL_SIFT_BILINEAR_ORIENTATIONS is enabled in VLFeat's sift.c.
    c.preprocessorMacros = @{@"BILINEAR" : @1};
    if (@available(macOS 15.0, *)) {
      c.mathMode = MTLMathModeSafe;
    } else {
      c.fastMathEnabled = NO;
    }
    NSError* error = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:@(kSource)
                                              options:c
                                                error:&error];
    THROW_CHECK(lib != nil) << error.localizedDescription.UTF8String;
    const auto make = [&](NSString* name) {
      id<MTLComputePipelineState> p = [device
          newComputePipelineStateWithFunction:[lib newFunctionWithName:name]
                                        error:nil];
      THROW_CHECK(p != nil) << name.UTF8String;
      return p;
    };
    convolve = make(@"convolve");
    downsample = make(@"downsample");
    extrema = make(@"extrema");
    orient = make(@"orientations");
    describe = make(@"describe");
    count = Buffer(sizeof(uint32_t));
    candidates = Buffer(kCapacity * sizeof(Candidate));
  }

  id<MTLBuffer> Buffer(const size_t bytes) {
    id<MTLBuffer> b =
        [device newBufferWithLength:std::max<size_t>(bytes, 64)
                            options:MTLResourceStorageModeShared];
    THROW_CHECK(b != nil) << "Out of GPU memory";
    return b;
  }

  void Finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    THROW_CHECK(cb.status == MTLCommandBufferStatusCompleted)
        << "Metal SIFT failed";
  }

  void Smooth(id<MTLComputeCommandEncoder> e,
              id<MTLBuffer> in,
              id<MTLBuffer> out,
              const int w,
              const int h,
              const double sigma) {
    const int r = std::max(static_cast<int>(std::ceil(4.0 * sigma)), 1);
    std::vector<float> f(2 * r + 1);
    float acc = 0;
    for (int j = 0; j < 2 * r + 1; ++j) {
      const float d = static_cast<float>(j - r) / static_cast<float>(sigma);
      f[j] = static_cast<float>(std::exp(-0.5 * (d * d)));
      acc += f[j];
    }
    for (float& v : f) v /= acc;
    [e setComputePipelineState:convolve];
    [e setBytes:f.data() length:f.size() * sizeof(float) atIndex:3];
    for (int pass = 0; pass < 2; ++pass) {
      // VLFeat filters the columns first.
      const ConvParams p = {w, h, r, pass == 0 ? 1 : 0};
      [e setBytes:&p length:sizeof(p) atIndex:0];
      [e setBuffer:pass == 0 ? in : temp offset:0 atIndex:1];
      [e setBuffer:pass == 0 ? temp : out offset:0 atIndex:2];
      [e dispatchThreads:MTLSizeMake(w, h, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    }
  }

  // Input image at the resolution of the first octave.
  std::vector<float> FirstImage(const uint8_t* data, int w, int h) const {
    std::vector<float> im(static_cast<size_t>(w) * h);
    for (size_t i = 0; i < im.size(); ++i) {
      im[i] = static_cast<float>(data[i]) / 255.0f;
    }
    for (int k = o.first_octave; k < 0; ++k) {
      std::vector<float> up(static_cast<size_t>(4) * w * h);
      for (int y = 0; y < 2 * h; ++y) {
        const int y0 = y / 2, y1 = std::min(y0 + (y & 1), h - 1);
        for (int x = 0; x < 2 * w; ++x) {
          const int x0 = x / 2, x1 = std::min(x0 + (x & 1), w - 1);
          const auto row = [&](const int yy) {
            const float a = im[static_cast<size_t>(yy) * w + x0];
            const float b = im[static_cast<size_t>(yy) * w + x1];
            return static_cast<float>(0.5 * (a + b));
          };
          up[static_cast<size_t>(y) * 2 * w + x] =
              static_cast<float>(0.5 * (row(y0) + row(y1)));
        }
      }
      im.swap(up);
      w *= 2;
      h *= 2;
    }
    if (o.first_octave > 0) {
      const int d = 1 << o.first_octave;
      std::vector<float> down;
      for (int y = 0; y < (h >> o.first_octave); ++y) {
        for (int x = 0; x < (w >> o.first_octave); ++x) {
          down.push_back(im[static_cast<size_t>(y) * d * w + x * d]);
        }
      }
      im.swap(down);
    }
    return im;
  }

  // Sub-pixel refinement of one extremum, as in vl_sift_detect.
  bool Refine(const Candidate& c, const int w, const int h, Keypoint* k) const {
    const int s = c.s;
    const float* g[4];
    for (int i = 0; i < 4; ++i) {
      g[i] = static_cast<const float*>(levels[s + i].contents);
    }
    int x = c.x, y = c.y, dx = 0, dy = 0;
    double Dx = 0, Dy = 0, Ds = 0, Dxx = 0, Dyy = 0, Dss = 0, Dxy = 0, Dxs = 0,
           Dys = 0, b[3] = {0, 0, 0}, center = 0;
    for (int iter = 0; iter < 5; ++iter) {
      x += dx;
      y += dy;
      const auto at = [&](const int ax, const int ay, const int as) -> double {
        const size_t i = static_cast<size_t>(y + ay) * w + (x + ax);
        return static_cast<float>(g[as + 2][i] - g[as + 1][i]);
      };
      center = at(0, 0, 0);
      Dx = 0.5 * (at(1, 0, 0) - at(-1, 0, 0));
      Dy = 0.5 * (at(0, 1, 0) - at(0, -1, 0));
      Ds = 0.5 * (at(0, 0, 1) - at(0, 0, -1));
      Dxx = at(1, 0, 0) + at(-1, 0, 0) - 2.0 * center;
      Dyy = at(0, 1, 0) + at(0, -1, 0) - 2.0 * center;
      Dss = at(0, 0, 1) + at(0, 0, -1) - 2.0 * center;
      Dxy = 0.25 * (at(1, 1, 0) + at(-1, -1, 0) - at(-1, 1, 0) - at(1, -1, 0));
      Dxs = 0.25 * (at(1, 0, 1) + at(-1, 0, -1) - at(-1, 0, 1) - at(1, 0, -1));
      Dys = 0.25 * (at(0, 1, 1) + at(0, -1, -1) - at(0, -1, 1) - at(0, 1, -1));
      double A[3][3] = {{Dxx, Dxy, Dxs}, {Dxy, Dyy, Dys}, {Dxs, Dys, Dss}};
      b[0] = -Dx;
      b[1] = -Dy;
      b[2] = -Ds;
      for (int j = 0; j < 3; ++j) {
        int maxi = -1;
        double maxabs = 0;
        for (int i = j; i < 3; ++i) {
          if (std::abs(A[i][j]) > maxabs) {
            maxabs = std::abs(A[i][j]);
            maxi = i;
          }
        }
        if (maxabs < 1e-10f) {
          b[0] = b[1] = b[2] = 0;
          break;
        }
        const double pivot = A[maxi][j];
        for (int jj = j; jj < 3; ++jj) {
          std::swap(A[maxi][jj], A[j][jj]);
          A[j][jj] /= pivot;
        }
        std::swap(b[j], b[maxi]);
        b[j] /= pivot;
        for (int ii = j + 1; ii < 3; ++ii) {
          const double f = A[ii][j];
          for (int jj = j; jj < 3; ++jj) A[ii][jj] -= f * A[j][jj];
          b[ii] -= f * b[j];
        }
      }
      for (int i = 2; i > 0; --i) {
        for (int ii = i - 1; ii >= 0; --ii) b[ii] -= b[i] * A[ii][i];
      }
      dx = ((b[0] > 0.6 && x < w - 2) ? 1 : 0) +
           ((b[0] < -0.6 && x > 1) ? -1 : 0);
      dy = ((b[1] > 0.6 && y < h - 2) ? 1 : 0) +
           ((b[1] < -0.6 && y > 1) ? -1 : 0);
      if (dx == 0 && dy == 0) break;
    }
    const double val = center + 0.5 * (Dx * b[0] + Dy * b[1] + Ds * b[2]);
    const double score = (Dxx + Dyy) * (Dxx + Dyy) / (Dxx * Dyy - Dxy * Dxy);
    const double xn = x + b[0], yn = y + b[1], sn = s + b[2];
    const double te = o.edge_threshold;
    const int S = o.octave_resolution;
    if (!(std::abs(val) > o.peak_threshold && score < (te + 1) * (te + 1) / te &&
          score >= 0 && std::abs(b[0]) < 1.5 && std::abs(b[1]) < 1.5 &&
          std::abs(b[2]) < 1.5 && xn >= 0 && xn <= w - 1 && yn >= 0 &&
          yn <= h - 1 && sn >= -1 && sn <= S + 1)) {
      return false;
    }
    k->s = s;
    k->x = xn;
    k->y = yn;
    k->sigma = 1.6 * std::pow(2.0, 1.0 / S) * std::pow(2.0, sn / S);
    return true;
  }

  void Octave(const int octave,
              const int w,
              const int h,
              const bool descriptors,
              std::vector<Level>* result) {
    const int S = o.octave_resolution;
    *static_cast<uint32_t*>(count.contents) = 0;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (w > 2 && h > 2) {
      [e setComputePipelineState:extrema];
      [e setBuffer:count offset:0 atIndex:5];
      [e setBuffer:candidates offset:0 atIndex:6];
      for (int s = 0; s <= S - 1; ++s) {
        const ExtremaParams p = {
            w, h, kCapacity, static_cast<float>(0.8 * o.peak_threshold), s};
        [e setBytes:&p length:sizeof(p) atIndex:0];
        for (int i = 0; i < 4; ++i) {
          [e setBuffer:levels[s + i] offset:0 atIndex:1 + i];
        }
        [e dispatchThreads:MTLSizeMake(w - 2, h - 2, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
      }
    }
    [e endEncoding];
    Finish(cb);
    const uint32_t found = *static_cast<uint32_t*>(count.contents);
    if (found > kCapacity) {
      LOG(WARNING) << "Too many SIFT extrema: " << found;
    }
    const Candidate* p = static_cast<const Candidate*>(candidates.contents);
    std::vector<Candidate> list(p, p + std::min(found, kCapacity));
    std::sort(list.begin(), list.end(), [](const Candidate& a, const Candidate& b) {
      return std::tie(a.s, a.y, a.x) < std::tie(b.s, b.y, b.x);
    });
    std::vector<Keypoint> keys;
    for (const Candidate& c : list) {
      Keypoint k;
      if (Refine(c, w, h, &k)) keys.push_back(k);
    }
    if (keys.empty()) return;

    std::vector<uint32_t> first(S + 1, 0);
    for (const Keypoint& k : keys) ++first[k.s + 1];
    for (int s = 0; s < S; ++s) first[s + 1] += first[s];

    id<MTLBuffer> kb = Buffer(keys.size() * sizeof(GpuKeypoint));
    GpuKeypoint* kp = static_cast<GpuKeypoint*>(kb.contents);
    for (size_t i = 0; i < keys.size(); ++i) {
      kp[i] = {static_cast<float>(keys[i].x),
               static_cast<float>(keys[i].y),
               static_cast<float>(keys[i].sigma),
               0};
    }
    id<MTLBuffer> ab = Buffer(keys.size() * sizeof(Angles));
    Angles* angles = static_cast<Angles*>(ab.contents);
    if (o.upright) {
      for (size_t i = 0; i < keys.size(); ++i) angles[i] = {1, {0, 0, 0, 0}};
    } else {
      Run(orient, w, h, S, first, kb, ab);
    }

    std::vector<uint32_t> dfirst(S + 1, 0);
    std::vector<std::pair<size_t, float>> oriented;
    for (int s = 0; s < S; ++s) {
      for (size_t i = first[s]; i < first[s + 1]; ++i) {
        for (int a = 0; a < std::min(angles[i].num, o.max_num_orientations);
             ++a) {
          oriented.emplace_back(i, angles[i].angle[a]);
        }
      }
      dfirst[s + 1] = oriented.size();
    }
    id<MTLBuffer> db = nil;
    if (descriptors && !oriented.empty()) {
      id<MTLBuffer> ob = Buffer(oriented.size() * sizeof(GpuKeypoint));
      GpuKeypoint* q = static_cast<GpuKeypoint*>(ob.contents);
      for (size_t i = 0; i < oriented.size(); ++i) {
        q[i] = kp[oriented[i].first];
        q[i].angle = oriented[i].second;
      }
      db = Buffer(oriented.size() * 128 * sizeof(float));
      Run(describe, w, h, S, dfirst, ob, db);
    }
    const double xper = std::pow(2.0, octave);
    for (int s = 0; s < S; ++s) {
      if (first[s + 1] == first[s]) continue;
      Level level;
      level.num_keypoints = first[s + 1] - first[s];
      level.features.resize(dfirst[s + 1] - dfirst[s]);
      for (size_t i = 0; i < level.features.size(); ++i) {
        const auto& [index, angle] = oriented[dfirst[s] + i];
        Feature& f = level.features[i];
        f.x = static_cast<float>(keys[index].x * xper) + 0.5f;
        f.y = static_cast<float>(keys[index].y * xper) + 0.5f;
        f.sigma = static_cast<float>(keys[index].sigma * xper);
        f.angle = angle;
        if (db != nil) {
          memcpy(f.descriptor,
                 static_cast<const float*>(db.contents) + (dfirst[s] + i) * 128,
                 sizeof(f.descriptor));
        }
      }
      result->push_back(std::move(level));
    }
  }

  void Run(id<MTLComputePipelineState> pipeline,
           const int w,
           const int h,
           const int S,
           const std::vector<uint32_t>& first,
           id<MTLBuffer> in,
           id<MTLBuffer> out) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:pipeline];
    [e setBuffer:in offset:0 atIndex:2];
    [e setBuffer:out offset:0 atIndex:3];
    for (int s = 0; s < S; ++s) {
      if (first[s + 1] == first[s]) continue;
      const OctaveParams p = {w, h, s, first[s]};
      [e setBytes:&p length:sizeof(p) atIndex:0];
      [e setBuffer:levels[s + 1] offset:0 atIndex:1];
      [e dispatchThreads:MTLSizeMake(first[s + 1] - first[s], 1, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    [e endEncoding];
    Finish(cb);
  }
};

SiftMetalExtractor::SiftMetalExtractor(const Options& options)
    : impl_(std::make_unique<Impl>(options)) {}
SiftMetalExtractor::~SiftMetalExtractor() = default;

bool SiftMetalExtractor::Extract(const int width,
                                 const int height,
                                 const uint8_t* data,
                                 const bool descriptors,
                                 std::vector<Level>* levels) {
  Impl& m = *impl_;
  levels->clear();
  const int S = m.o.octave_resolution;
  const int f = m.o.first_octave;
  const auto scale = [](const int v, const int o) {
    return o < 0 ? v << -o : v >> o;
  };
  int w = scale(width, f), h = scale(height, f);
  int num_octaves = m.o.num_octaves;
  if (num_octaves < 0) {
    num_octaves = std::max(
        static_cast<int>(std::floor(std::log2(std::min(width, height)))) - f - 3,
        1);
  }
  if (w < 3 || h < 3) return true;
  if (m.width != w || m.height != h) {
    const size_t bytes = static_cast<size_t>(w) * h * sizeof(float);
    m.levels.clear();
    for (int i = 0; i < S + 3; ++i) m.levels.push_back(m.Buffer(bytes));
    m.temp = m.Buffer(bytes);
    m.base = m.Buffer(bytes);
    m.width = w;
    m.height = h;
  }
  const double sigmak = std::pow(2.0, 1.0 / S);
  const double sigma0 = 1.6 * sigmak;
  const double dsigma0 = sigma0 * std::sqrt(1.0 - 1.0 / (sigmak * sigmak));
  {
    const std::vector<float> im = m.FirstImage(data, width, height);
    memcpy(m.base.contents, im.data(), im.size() * sizeof(float));
  }
  for (int i = 0; i < num_octaves; ++i) {
    @autoreleasepool {
      const int octave = f + i;
      id<MTLCommandBuffer> cb = [m.queue commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      if (i > 0) {
        // Next octave: level s_min + S of the previous one, halved.
        const int nw = scale(width, octave), nh = scale(height, octave);
        if (nw < 3 || nh < 3) {
          [e endEncoding];
          break;
        }
        const ConvParams p = {w, h, nw, 0};
        [e setComputePipelineState:m.downsample];
        [e setBytes:&p length:sizeof(p) atIndex:0];
        [e setBuffer:m.levels[S] offset:0 atIndex:1];
        [e setBuffer:m.base offset:0 atIndex:2];
        [e dispatchThreads:MTLSizeMake(nw, nh, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        w = nw;
        h = nh;
      }
      const double sa = sigma0 / sigmak;
      const double sb = 0.5 * std::pow(2.0, -f);
      if (i == 0 && sa > sb) {
        m.Smooth(e, m.base, m.levels[0], w, h, std::sqrt(sa * sa - sb * sb));
      } else {
        std::swap(m.base, m.levels[0]);
      }
      for (int s = 0; s <= S + 1; ++s) {
        m.Smooth(e,
                 m.levels[s],
                 m.levels[s + 1],
                 w,
                 h,
                 dsigma0 * std::pow(sigmak, s));
      }
      [e endEncoding];
      m.Finish(cb);
      m.Octave(octave, w, h, descriptors, levels);
    }
  }
  return true;
}

}  // namespace colmap
