// SIFT detection and description on Apple GPUs. Follows VLFeat's sift.c, so the
// features agree with the CPU extractor up to floating point rounding.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace colmap {

class SiftMetalExtractor {
 public:
  struct Options {
    int num_octaves = 4;
    int octave_resolution = 3;
    int first_octave = 0;
    double peak_threshold = 0;
    double edge_threshold = 10;
    int max_num_orientations = 2;
    bool upright = false;
  };
  struct Feature {
    float x, y, sigma, angle;
    // Histogram normalized to unit L2 norm, truncated at 0.2 and renormalized.
    float descriptor[128];
  };
  // One DoG level; num_keypoints counts keypoints before orientation assignment.
  struct Level {
    size_t num_keypoints = 0;
    std::vector<Feature> features;
  };

  explicit SiftMetalExtractor(const Options& options);
  ~SiftMetalExtractor();

  // Levels are ordered from fine to coarse.
  bool Extract(int width,
               int height,
               const uint8_t* data,
               bool descriptors,
               std::vector<Level>* levels);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace colmap
