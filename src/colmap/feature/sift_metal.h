// Exact brute-force SIFT matching on Apple GPUs.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace colmap {

class SiftMetalMatcher {
 public:
  // Geometry of one feature for guided matching: a point (bearing or
  // homogeneous pixel), the two columns of d(point) / d(pixel), and the
  // transformed point (E * x1 or E^T * x2, resp. H * x1 dehomogenized).
  struct FeatureGeometry {
    float x[3], j0[3], j1[3], line[3];
  };
  enum class Mode : int { kNone = 0, kEpipolar = 1, kHomography = 2 };

  SiftMetalMatcher();
  ~SiftMetalMatcher();

  // Uploads descriptors (N x 128 bytes, row major), slot 0 or 1.
  void SetDescriptors(int slot, uint64_t key, const uint8_t* data, size_t num);
  // For each feature in `slot`, the index of its accepted match in the other
  // slot or -1, for both directions at once.
  void Match(float max_distance,
             float max_ratio,
             bool both_directions,
             Mode mode,
             const std::vector<FeatureGeometry>* geometry1,
             const std::vector<FeatureGeometry>* geometry2,
             float max_residual,
             std::vector<int>* matches_1to2,
             std::vector<int>* matches_2to1);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace colmap
