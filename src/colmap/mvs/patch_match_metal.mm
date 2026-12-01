#include "colmap/mvs/patch_match_metal.h"

#include "colmap/mvs/patch_match_metal_shaders.h"
#include "colmap/util/logging.h"
#include "colmap/util/timer.h"

#include <cmath>
#include <cstring>
#include <map>
#include <mutex>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

namespace colmap {
namespace mvs {
namespace {

constexpr int kNumTformParams = 4 + 9 + 3 + 3 + 12 + 12;
// Rows per command buffer: keeps every submission short, so the system
// watchdog does not fire and the display stays responsive.
constexpr int kRowsPerSubmit = 64;

struct Params {
  float refK[4];
  float refInvK[4];
  int width, height, num_src, row;
  uint32_t seed;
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

struct RotateParams {
  int width, height, channels, rotate_normal;
};

id<MTLDevice> Device() {
  static id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  return device;
}

id<MTLLibrary> Library(const int radius, const int step, const int num_src) {
  static std::mutex mutex;
  static std::map<std::tuple<int, int, int>, id<MTLLibrary>> cache;
  std::lock_guard<std::mutex> lock(mutex);
  const auto key = std::make_tuple(radius, step, num_src);
  const auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
  options.preprocessorMacros =
      @{@"KR" : @(radius), @"KS" : @(step), @"NSRC" : @(num_src)};
  // NaNs (empty probability sums, points behind a camera) must keep IEEE
  // comparison semantics, like in the CUDA kernels.
  if (@available(macOS 15.0, *)) {
    options.mathMode = MTLMathModeSafe;
  } else {
    options.fastMathEnabled = NO;
  }
  NSError* error = nil;
  id<MTLLibrary> library =
      [Device() newLibraryWithSource:@(kPatchMatchMetalSource)
                             options:options
                               error:&error];
  THROW_CHECK(library != nil) << error.localizedDescription.UTF8String;
  return cache[key] = library;
}

}  // namespace

int GetNumMetalDevices() { return Device() != nil ? 1 : 0; }

struct PatchMatchMetal::Impl {
  Impl(const PatchMatchOptions& options, const PatchMatch::Problem& problem)
      : options(options), problem(problem) {}

  const PatchMatchOptions options;
  const PatchMatch::Problem problem;
  id<MTLCommandQueue> queue;
  id<MTLLibrary> library;
  int width = 0, height = 0, num_src = 0, rotation = 0;
  float K[4][4], invK[4][4];
  std::vector<float> poses[4];
  id<MTLBuffer> poses_buffer[4];
  id<MTLTexture> ref, src, src_depth;
  id<MTLBuffer> depth, normal, cost, sel, prev_sel, forward, prev_depth,
      prev_normal, sum, squared, mask;
  Params params;

  id<MTLBuffer> Buffer(const size_t bytes) {
    id<MTLBuffer> b =
        [Device() newBufferWithLength:std::max<size_t>(bytes, 16)
                              options:MTLResourceStorageModeShared];
    THROW_CHECK(b != nil) << "Out of GPU memory, requested " << bytes
                          << " bytes; reduce max_image_size";
    return b;
  }

  id<MTLComputePipelineState> Pipeline(const char* name,
                                       const bool geom = false,
                                       const bool filter_photo = false,
                                       const bool filter_geom = false) {
    MTLFunctionConstantValues* c = [[MTLFunctionConstantValues alloc] init];
    [c setConstantValue:&geom type:MTLDataTypeBool atIndex:0];
    [c setConstantValue:&filter_photo type:MTLDataTypeBool atIndex:1];
    [c setConstantValue:&filter_geom type:MTLDataTypeBool atIndex:2];
    NSError* error = nil;
    id<MTLFunction> f = [library newFunctionWithName:@(name)
                                      constantValues:c
                                               error:&error];
    THROW_CHECK(f != nil) << name << ": "
                          << error.localizedDescription.UTF8String;
    id<MTLComputePipelineState> p =
        [Device() newComputePipelineStateWithFunction:f error:&error];
    THROW_CHECK(p != nil) << name << ": "
                          << error.localizedDescription.UTF8String;
    return p;
  }

  void Submit(id<MTLCommandBuffer> cb, const bool wait) {
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
      if (done.status == MTLCommandBufferStatusError) {
        LOG(ERROR) << "Metal command buffer failed: "
                   << done.error.localizedDescription.UTF8String;
      }
    }];
    [cb commit];
    if (wait) {
      [cb waitUntilCompleted];
      THROW_CHECK(cb.status == MTLCommandBufferStatusCompleted)
          << "Metal command buffer failed";
    }
  }

  id<MTLTexture> Texture(const MTLPixelFormat format,
                         const size_t w,
                         const size_t h,
                         const size_t layers,
                         const bool write = false) {
    MTLTextureDescriptor* d = [[MTLTextureDescriptor alloc] init];
    d.textureType = layers > 0 ? MTLTextureType2DArray : MTLTextureType2D;
    d.pixelFormat = format;
    d.width = w;
    d.height = h;
    d.arrayLength = std::max<size_t>(layers, 1);
    d.storageMode = MTLStorageModeShared;
    d.usage =
        MTLTextureUsageShaderRead | (write ? MTLTextureUsageShaderWrite : 0);
    id<MTLTexture> t = [Device() newTextureWithDescriptor:d];
    THROW_CHECK(t != nil) << "Cannot allocate Metal texture";
    return t;
  }

  void UpdateIntrinsics() {
    memcpy(params.refK, K[rotation], sizeof(params.refK));
    memcpy(params.refInvK, invK[rotation], sizeof(params.refInvK));
    params.width = width;
    params.height = height;
  }

  void Init() {
    const Image& ref_image = problem.images->at(problem.ref_image_idx);
    width = ref_image.GetWidth();
    height = ref_image.GetHeight();
    num_src = problem.src_image_idxs.size();
    queue = [Device() newCommandQueue];
    library = Library(options.window_radius, options.window_step, num_src);

    InitTransforms(ref_image);

    memset(&params, 0, sizeof(params));
    params.num_src = num_src;
    params.seed = 7919u * static_cast<uint32_t>(problem.ref_image_idx) + 1u;
    params.depth_min = options.depth_min;
    params.depth_max = options.depth_max;
    params.num_samples = options.num_samples;
    params.sigma_spatial = options.sigma_spatial;
    params.sigma_color = options.sigma_color;
    params.ncc_sigma = options.ncc_sigma;
    params.min_triangulation_angle =
        options.min_triangulation_angle * M_PI / 180.0;
    params.incident_angle_sigma = options.incident_angle_sigma;
    params.geom_regularizer = options.geom_consistency_regularizer;
    params.geom_max_cost = options.geom_consistency_max_cost;
    params.filter_min_ncc = options.filter_min_ncc;
    params.filter_min_triangulation_angle =
        options.filter_min_triangulation_angle * M_PI / 180.0;
    params.filter_min_num_consistent = options.filter_min_num_consistent;
    params.filter_geom_max_cost = options.filter_geom_consistency_max_cost;
    params.ncc_norm_factor =
        2.0f / (std::sqrt(2.0f * M_PI) * options.ncc_sigma *
                std::erf(2.0f / (options.ncc_sigma * 1.414213562f)));
    UpdateIntrinsics();

    ref = Texture(MTLPixelFormatR8Unorm, width, height, 0, true);
    [ref replaceRegion:MTLRegionMake2D(0, 0, width, height)
           mipmapLevel:0
             withBytes:ref_image.GetBitmap().RowMajorData().data()
           bytesPerRow:ref_image.GetBitmap().Pitch()];
    InitSourceImages();

    const size_t n = static_cast<size_t>(width) * height;
    const size_t max_dim = std::max(width, height);
    depth = Buffer(n * sizeof(float));
    normal = Buffer(n * 3 * sizeof(float));
    cost = Buffer(n * num_src * sizeof(float));
    sel = Buffer(n * num_src * sizeof(float));
    prev_sel = Buffer(n * num_src * sizeof(float));
    sum = Buffer(n * sizeof(float));
    squared = Buffer(n * sizeof(float));
    forward = Buffer(max_dim * num_src * sizeof(float));
    prev_depth = Buffer(max_dim * sizeof(float));
    prev_normal = Buffer(max_dim * 3 * sizeof(float));
    mask = Buffer(16);
    float* prev = static_cast<float*>(prev_sel.contents);
    std::fill(prev, prev + n * num_src, 0.5f);

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:Pipeline("filterRef")];
    [e setBytes:&params length:sizeof(params) atIndex:0];
    [e setBuffer:sum offset:0 atIndex:1];
    [e setBuffer:squared offset:0 atIndex:2];
    [e setTexture:ref atIndex:0];
    [e dispatchThreads:MTLSizeMake(width, height, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    if (!options.geom_consistency) {
      [e setComputePipelineState:Pipeline("initMaps")];
      [e setBuffer:depth offset:0 atIndex:1];
      [e setBuffer:normal offset:0 atIndex:2];
      [e dispatchThreads:MTLSizeMake(width, height, 1)
          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    [e endEncoding];
    Submit(cb, true);

    if (options.geom_consistency) {
      const DepthMap& d = problem.depth_maps->at(problem.ref_image_idx);
      memcpy(depth.contents, d.GetPtr(), n * sizeof(float));
      const NormalMap& m = problem.normal_maps->at(problem.ref_image_idx);
      const float* in = m.GetPtr();
      float* out = static_cast<float*>(normal.contents);
      for (size_t i = 0; i < n; ++i) {
        for (int c = 0; c < 3; ++c) out[3 * i + c] = in[c * n + i];
      }
    }
  }

  void InitSourceImages() {
    size_t max_w = 0, max_h = 0;
    for (const int idx : problem.src_image_idxs) {
      max_w = std::max(max_w, problem.images->at(idx).GetWidth());
      max_h = std::max(max_h, problem.images->at(idx).GetHeight());
    }
    src = Texture(MTLPixelFormatR8Unorm, max_w, max_h, num_src);
    src_depth = options.geom_consistency
                    ? Texture(MTLPixelFormatR32Float, max_w, max_h, num_src)
                    : Texture(MTLPixelFormatR32Float, 1, 1, 1);
    // Smaller images are padded with zeros, as in the CUDA version.
    const std::vector<float> zeros(max_w * max_h, 0.0f);
    for (int i = 0; i < num_src; ++i) {
      const Image& image = problem.images->at(problem.src_image_idxs[i]);
      const size_t w = image.GetWidth(), h = image.GetHeight();
      const MTLRegion full = MTLRegionMake2D(0, 0, max_w, max_h);
      const MTLRegion part = MTLRegionMake2D(0, 0, w, h);
      if (w < max_w || h < max_h) {
        [src replaceRegion:full
               mipmapLevel:0
                     slice:i
                 withBytes:zeros.data()
               bytesPerRow:max_w
             bytesPerImage:0];
      }
      [src replaceRegion:part
             mipmapLevel:0
                   slice:i
               withBytes:image.GetBitmap().RowMajorData().data()
             bytesPerRow:image.GetBitmap().Pitch()
           bytesPerImage:0];
      if (options.geom_consistency) {
        const DepthMap& d = problem.depth_maps->at(problem.src_image_idxs[i]);
        if (w < max_w || h < max_h) {
          [src_depth replaceRegion:full
                       mipmapLevel:0
                             slice:i
                         withBytes:zeros.data()
                       bytesPerRow:max_w * sizeof(float)
                     bytesPerImage:0];
        }
        [src_depth replaceRegion:part
                     mipmapLevel:0
                           slice:i
                       withBytes:d.GetPtr()
                     bytesPerRow:w * sizeof(float)
                   bytesPerImage:0];
      }
    }
  }

  // Pixel (c, r) is centered at (c + 0.5, r + 0.5) in the camera models and at
  // (c, r) here, so the principal points move by half a pixel.
  void InitTransforms(const Image& ref_image) {
    for (int i = 0; i < 4; ++i) {
      K[i][0] = ref_image.GetK()[0];
      K[i][1] = ref_image.GetK()[2] - 0.5f;
      K[i][2] = ref_image.GetK()[4];
      K[i][3] = ref_image.GetK()[5] - 0.5f;
    }
    // Rotated by 90 degrees.
    std::swap(K[1][0], K[1][2]);
    std::swap(K[1][1], K[1][3]);
    K[1][3] = width - 1 - K[1][3];
    // Rotated by 180 degrees.
    K[2][1] = width - 1 - K[2][1];
    K[2][3] = height - 1 - K[2][3];
    // Rotated by 270 degrees.
    std::swap(K[3][0], K[3][2]);
    std::swap(K[3][1], K[3][3]);
    K[3][1] = height - 1 - K[3][1];
    for (int i = 0; i < 4; ++i) {
      invK[i][0] = 1.0f / K[i][0];
      invK[i][1] = -K[i][1] / K[i][0];
      invK[i][2] = 1.0f / K[i][2];
      invK[i][3] = -K[i][3] / K[i][2];
    }
    float R[9], T[3];
    memcpy(R, ref_image.GetR(), sizeof(R));
    memcpy(T, ref_image.GetT(), sizeof(T));
    const float R_z90[9] = {0, 1, 0, -1, 0, 0, 0, 0, 1};
    for (int i = 0; i < 4; ++i) {
      poses[i].resize(static_cast<size_t>(kNumTformParams) * num_src);
      float* p = poses[i].data();
      for (const int idx : problem.src_image_idxs) {
        const Image& image = problem.images->at(idx);
        float src_K[9];
        memcpy(src_K, image.GetK(), sizeof(src_K));
        src_K[2] -= 0.5f;
        src_K[5] -= 0.5f;
        const float k[4] = {src_K[0], src_K[2], src_K[4], src_K[5]};
        memcpy(p, k, sizeof(k));
        float rel_R[9], rel_T[3];
        ComputeRelativePose(R, T, image.GetR(), image.GetT(), rel_R, rel_T);
        memcpy(p + 4, rel_R, sizeof(rel_R));
        memcpy(p + 13, rel_T, sizeof(rel_T));
        ComputeProjectionCenter(rel_R, rel_T, p + 16);
        ComposeProjectionMatrix(src_K, rel_R, rel_T, p + 19);
        ComposeInverseProjectionMatrix(src_K, rel_R, rel_T, p + 31);
        p += kNumTformParams;
      }
      poses_buffer[i] =
          [Device() newBufferWithBytes:poses[i].data()
                                length:poses[i].size() * sizeof(float)
                               options:MTLResourceStorageModeShared];
      RotatePose(R_z90, R, T);
    }
  }

  // Encodes the rotation of one buffer and replaces it by the result.
  void RotateBuffer(id<MTLComputeCommandEncoder> e,
                    id<MTLComputePipelineState> pipeline,
                    __strong id<MTLBuffer>* buffer,
                    const int channels,
                    const size_t elem_size,
                    const bool rotate_normal = false) {
    id<MTLBuffer> out =
        Buffer(static_cast<size_t>(width) * height * channels * elem_size);
    const RotateParams rp = {width, height, channels, rotate_normal ? 1 : 0};
    [e setComputePipelineState:pipeline];
    [e setBytes:&rp length:sizeof(rp) atIndex:0];
    [e setBuffer:*buffer offset:0 atIndex:1];
    [e setBuffer:out offset:0 atIndex:2];
    [e dispatchThreads:MTLSizeMake(width, height, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    *buffer = out;
  }

  void Run() {
    Timer timer;
    timer.Start();
    const bool geom = options.geom_consistency;
    id<MTLComputePipelineState> init_cost = Pipeline("initialCost");
    id<MTLComputePipelineState> backward = Pipeline("backwardPass");
    id<MTLComputePipelineState> sweep_row = Pipeline("sweepRow", geom);
    id<MTLComputePipelineState> sweep_filter =
        Pipeline("sweepRow", geom, true, geom);
    id<MTLComputePipelineState> rot_float = Pipeline("rotateFloat");
    id<MTLComputePipelineState> rot_byte = Pipeline("rotateByte");
    id<MTLComputePipelineState> rot_tex = Pipeline("rotateTexture");

    for (int row = 0; row < height; row += kRowsPerSubmit) {
      @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        params.row = row;
        [e setComputePipelineState:init_cost];
        [e setBytes:&params length:sizeof(params) atIndex:0];
        [e setBuffer:cost offset:0 atIndex:1];
        [e setBuffer:depth offset:0 atIndex:2];
        [e setBuffer:normal offset:0 atIndex:3];
        [e setBuffer:sum offset:0 atIndex:4];
        [e setBuffer:squared offset:0 atIndex:5];
        [e setBuffer:poses_buffer[0] offset:0 atIndex:6];
        [e setTexture:ref atIndex:0];
        [e setTexture:src atIndex:1];
        const int rows = std::min(kRowsPerSubmit, height - row);
        [e dispatchThreads:MTLSizeMake(width, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 4, 1)];
        [e endEncoding];
        Submit(cb, row + kRowsPerSubmit >= height);
      }
    }

    const int total = options.num_iterations * 4;
    for (int iter = 0; iter < options.num_iterations; ++iter) {
      for (int sweep = 0; sweep < 4; ++sweep) {
        const bool last = iter == options.num_iterations - 1 && sweep == 3;
        const bool filter = last && options.filter;
        if (filter) {
          mask = Buffer(static_cast<size_t>(width) * height * num_src);
        }
        params.perturbation = 1.0f / std::pow(2.0f, iter + sweep / 4.0f);
        params.prev_sel_prob_weight =
            static_cast<float>(iter * 4 + sweep) / total;
        params.seed = params.seed * 1664525u + 1013904223u;
        @autoreleasepool {
          id<MTLCommandBuffer> cb = [queue commandBuffer];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setComputePipelineState:backward];
          [e setBytes:&params length:sizeof(params) atIndex:0];
          [e setBuffer:cost offset:0 atIndex:1];
          [e setBuffer:sel offset:0 atIndex:2];
          [e setBuffer:forward offset:0 atIndex:3];
          [e dispatchThreads:MTLSizeMake(width, num_src, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          [e endEncoding];
          Submit(cb, false);
        }
        for (int row0 = 0; row0 < height; row0 += kRowsPerSubmit) {
          @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            // Serial encoder: every dispatch sees the previous row's results.
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:filter ? sweep_filter : sweep_row];
            [e setBytes:&params length:sizeof(params) atIndex:0];
            [e setBuffer:cost offset:0 atIndex:1];
            [e setBuffer:depth offset:0 atIndex:2];
            [e setBuffer:normal offset:0 atIndex:3];
            [e setBuffer:sum offset:0 atIndex:4];
            [e setBuffer:squared offset:0 atIndex:5];
            [e setBuffer:poses_buffer[rotation] offset:0 atIndex:6];
            [e setBuffer:sel offset:0 atIndex:7];
            [e setBuffer:prev_sel offset:0 atIndex:8];
            [e setBuffer:forward offset:0 atIndex:9];
            [e setBuffer:prev_depth offset:0 atIndex:10];
            [e setBuffer:prev_normal offset:0 atIndex:11];
            [e setBuffer:mask offset:0 atIndex:12];
            [e setTexture:ref atIndex:0];
            [e setTexture:src atIndex:1];
            [e setTexture:src_depth atIndex:2];
            const int end = std::min(row0 + kRowsPerSubmit, height);
            for (int row = row0; row < end; ++row) {
              [e setBytes:&row length:sizeof(row) atIndex:13];
              [e dispatchThreads:MTLSizeMake(width, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [e endEncoding];
            Submit(cb, end == height);
          }
        }
        Rotate(rot_float, rot_byte, rot_tex, filter);
      }
    }
    VLOG(1) << "Metal PatchMatch: " << timer.ElapsedSeconds() << " s";
  }

  void Rotate(id<MTLComputePipelineState> rot_float,
              id<MTLComputePipelineState> rot_byte,
              id<MTLComputePipelineState> rot_tex,
              const bool with_mask) {
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      RotateBuffer(e, rot_float, &depth, 1, sizeof(float));
      RotateBuffer(e, rot_float, &normal, 3, sizeof(float), true);
      RotateBuffer(e, rot_float, &sum, 1, sizeof(float));
      RotateBuffer(e, rot_float, &squared, 1, sizeof(float));
      RotateBuffer(e, rot_float, &cost, num_src, sizeof(float));
      RotateBuffer(e, rot_float, &sel, num_src, sizeof(float));
      std::swap(prev_sel, sel);
      if (with_mask) RotateBuffer(e, rot_byte, &mask, num_src, 1);
      id<MTLTexture> out =
          Texture(MTLPixelFormatR8Unorm, height, width, 0, true);
      [e setComputePipelineState:rot_tex];
      [e setTexture:ref atIndex:0];
      [e setTexture:out atIndex:1];
      [e dispatchThreads:MTLSizeMake(width, height, 1)
          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      [e endEncoding];
      Submit(cb, true);
      ref = out;
    }
    std::swap(width, height);
    rotation = (rotation + 1) % 4;
    UpdateIntrinsics();
  }
};

PatchMatchMetal::PatchMatchMetal(const PatchMatchOptions& options,
                                 const PatchMatch::Problem& problem)
    : impl_(std::make_unique<Impl>(options, problem)) {
  THROW_CHECK_GT(GetNumMetalDevices(), 0);
  impl_->Init();
}

PatchMatchMetal::~PatchMatchMetal() = default;

void PatchMatchMetal::Run() { impl_->Run(); }

DepthMap PatchMatchMetal::GetDepthMap() const {
  Mat<float> mat(impl_->width, impl_->height, 1);
  memcpy(mat.GetPtr(), impl_->depth.contents, mat.GetNumBytes());
  return DepthMap(mat, impl_->options.depth_min, impl_->options.depth_max);
}

NormalMap PatchMatchMetal::GetNormalMap() const {
  Mat<float> mat(impl_->width, impl_->height, 3);
  const size_t n = static_cast<size_t>(impl_->width) * impl_->height;
  const float* in = static_cast<const float*>(impl_->normal.contents);
  for (size_t i = 0; i < n; ++i) {
    for (int c = 0; c < 3; ++c) mat.GetPtr()[c * n + i] = in[3 * i + c];
  }
  return NormalMap(mat);
}

Mat<float> PatchMatchMetal::GetSelProbMap() const {
  const int depth = impl_->num_src;
  Mat<float> mat(impl_->width, impl_->height, depth);
  const size_t n = static_cast<size_t>(impl_->width) * impl_->height;
  const float* in = static_cast<const float*>(impl_->prev_sel.contents);
  for (size_t i = 0; i < n; ++i) {
    for (int c = 0; c < depth; ++c) mat.GetPtr()[c * n + i] = in[depth * i + c];
  }
  return mat;
}

std::vector<int> PatchMatchMetal::GetConsistentImageIdxs() const {
  std::vector<int> result;
  if (!impl_->options.filter) return result;
  const uint8_t* m = static_cast<const uint8_t*>(impl_->mask.contents);
  const int num_src = impl_->num_src;
  std::vector<int> pixel;
  for (int r = 0; r < impl_->height; ++r) {
    for (int c = 0; c < impl_->width; ++c) {
      pixel.clear();
      for (int d = 0; d < num_src; ++d) {
        if (*m++) pixel.push_back(impl_->problem.src_image_idxs[d]);
      }
      if (!pixel.empty()) {
        result.push_back(c);
        result.push_back(r);
        result.push_back(pixel.size());
        result.insert(result.end(), pixel.begin(), pixel.end());
      }
    }
  }
  return result;
}

}  // namespace mvs
}  // namespace colmap
