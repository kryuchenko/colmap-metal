#include "colmap/feature/sift_metal.h"

#include "colmap/util/logging.h"

#include <cmath>
#include <cstring>
#include <mutex>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

namespace colmap {
namespace {

const char* kSource = R"METAL(
#include <metal_stdlib>
using namespace metal;
struct Geometry { packed_float3 x, j0, j1, line; };
struct Params { uint n1, n2; int mode, swapped; float max_l2, max_ratio, max_residual; };
constant int kMode [[function_constant(0)]];

inline float l2(device const uchar4* a, device const uchar4* b) {
  float s = 0;
  for (int k = 0; k < 32; ++k) {
    const float4 d = float4(a[k]) - float4(b[k]);
    s += dot(d, d);
  }
  return s;
}
// Squared (tangent) Sampson error, symmetric in both features.
inline bool rejected(constant Params& p, Geometry a, device const Geometry& gb) {
  const Geometry b = gb;
  if (kMode == 2) {
    const float2 d = p.swapped ? float3(b.line).xy - float3(a.x).xy
                               : float3(a.line).xy - float3(b.x).xy;
    return !(dot(d, d) <= p.max_residual);
  }
  const float3 la = a.line, lb = b.line;
  const float num = dot(float3(b.x), la);
  const float4 g(dot(float3(a.j0), lb), dot(float3(a.j1), lb),
                 dot(float3(b.j0), la), dot(float3(b.j1), la));
  const float den = dot(g, g);
  return !(den > 0 && num * num <= p.max_residual * den);
}
kernel void match(constant Params& p [[buffer(0)]], device const uchar4* d1 [[buffer(1)]],
                  device const uchar4* d2 [[buffer(2)]], device int* out [[buffer(3)]],
                  device const Geometry* g1 [[buffer(4)]], device const Geometry* g2 [[buffer(5)]],
                  uint i [[thread_position_in_grid]]) {
  // Candidates rejected by the geometry count with a unit distance, as on the CPU.
  const float init = kMode != 0 ? 262144.0f : FLT_MAX;
  float best = init, second = init;
  int idx = -1;
  Geometry a;
  if (kMode != 0) a = g1[i];
  device const uchar4* x = d1 + i * 32;
  for (uint j = 0; j < p.n2; ++j) {
    if (kMode != 0 && rejected(p, a, g2[j])) continue;
    const float s = l2(x, d2 + j * 32);
    if (s < best) {
      second = best;
      best = s;
      idx = j;
    } else if (s < second) {
      second = s;
    }
  }
  const bool ok = idx >= 0 && best <= p.max_l2 && sqrt(best) < p.max_ratio * sqrt(second);
  out[i] = ok ? idx : -1;
}
)METAL";

struct Params {
  uint32_t n1, n2;
  int mode, swapped;
  float max_l2, max_ratio, max_residual;
};

}  // namespace

struct SiftMetalMatcher::Impl {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue;
  id<MTLComputePipelineState> pipelines[3];
  id<MTLBuffer> descriptors[2];
  uint64_t keys[2] = {UINT64_MAX, UINT64_MAX};
  uint32_t num[2] = {0, 0};

  Impl() {
    THROW_CHECK(device != nil) << "No Metal device";
    queue = [device newCommandQueue];
    NSError* error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:@(kSource)
                                                  options:nil
                                                    error:&error];
    THROW_CHECK(library != nil) << error.localizedDescription.UTF8String;
    for (int mode = 0; mode < 3; ++mode) {
      MTLFunctionConstantValues* c = [[MTLFunctionConstantValues alloc] init];
      [c setConstantValue:&mode type:MTLDataTypeInt atIndex:0];
      id<MTLFunction> f = [library newFunctionWithName:@"match"
                                        constantValues:c
                                                 error:&error];
      THROW_CHECK(f != nil) << error.localizedDescription.UTF8String;
      pipelines[mode] = [device newComputePipelineStateWithFunction:f
                                                              error:&error];
      THROW_CHECK(pipelines[mode] != nil)
          << error.localizedDescription.UTF8String;
    }
  }

  id<MTLBuffer> Buffer(const void* data, const size_t bytes) {
    id<MTLBuffer> b =
        data != nullptr && bytes > 0
            ? [device newBufferWithBytes:data
                                  length:bytes
                                 options:MTLResourceStorageModeShared]
            : [device newBufferWithLength:std::max<size_t>(bytes, 64)
                                  options:MTLResourceStorageModeShared];
    THROW_CHECK(b != nil) << "Out of GPU memory";
    return b;
  }
};

SiftMetalMatcher::SiftMetalMatcher() : impl_(std::make_unique<Impl>()) {}
SiftMetalMatcher::~SiftMetalMatcher() = default;

void SiftMetalMatcher::SetDescriptors(const int slot,
                                      const uint64_t key,
                                      const uint8_t* data,
                                      const size_t num) {
  if (impl_->keys[slot] == key) return;
  impl_->descriptors[slot] = impl_->Buffer(data, num * 128);
  impl_->num[slot] = num;
  impl_->keys[slot] = key;
}

void SiftMetalMatcher::Match(const float max_distance,
                             const float max_ratio,
                             const bool both_directions,
                             const Mode mode,
                             const std::vector<FeatureGeometry>* geometry1,
                             const std::vector<FeatureGeometry>* geometry2,
                             const float max_residual,
                             std::vector<int>* matches_1to2,
                             std::vector<int>* matches_2to1) {
  const uint32_t n[2] = {impl_->num[0], impl_->num[1]};
  matches_1to2->assign(n[0], -1);
  matches_2to1->assign(n[1], -1);
  if (n[0] == 0 || n[1] == 0) return;
  @autoreleasepool {
    const bool guided = mode != Mode::kNone;
    id<MTLBuffer> geometry[2];
    geometry[0] = guided ? impl_->Buffer(geometry1->data(),
                                         n[0] * sizeof(FeatureGeometry))
                         : impl_->Buffer(nullptr, 64);
    geometry[1] = guided ? impl_->Buffer(geometry2->data(),
                                         n[1] * sizeof(FeatureGeometry))
                         : impl_->Buffer(nullptr, 64);
    id<MTLBuffer> out[2] = {impl_->Buffer(nullptr, n[0] * sizeof(int)),
                            impl_->Buffer(nullptr, n[1] * sizeof(int))};
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:impl_->pipelines[static_cast<int>(mode)]];
    for (int d = 0; d < (both_directions ? 2 : 1); ++d) {
      const Params p = {n[d],
                        n[1 - d],
                        static_cast<int>(mode),
                        d,
                        262144.0f * max_distance * max_distance,
                        max_ratio,
                        max_residual};
      [e setBytes:&p length:sizeof(p) atIndex:0];
      [e setBuffer:impl_->descriptors[d] offset:0 atIndex:1];
      [e setBuffer:impl_->descriptors[1 - d] offset:0 atIndex:2];
      [e setBuffer:out[d] offset:0 atIndex:3];
      [e setBuffer:geometry[d] offset:0 atIndex:4];
      [e setBuffer:geometry[1 - d] offset:0 atIndex:5];
      [e dispatchThreads:MTLSizeMake(n[d], 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    THROW_CHECK(cb.status == MTLCommandBufferStatusCompleted)
        << "Metal matching failed: "
        << cb.error.localizedDescription.UTF8String;
    memcpy(matches_1to2->data(), out[0].contents, n[0] * sizeof(int));
    if (both_directions) {
      memcpy(matches_2to1->data(), out[1].contents, n[1] * sizeof(int));
    }
  }
}

}  // namespace colmap
