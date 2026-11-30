// Metal (Apple GPU) implementation of PatchMatch stereo, see patch_match_cuda.h.
#pragma once

#include "colmap/mvs/depth_map.h"
#include "colmap/mvs/image.h"
#include "colmap/mvs/normal_map.h"
#include "colmap/mvs/patch_match.h"

#include <memory>
#include <vector>

namespace colmap {
namespace mvs {

class PatchMatchMetal {
 public:
  PatchMatchMetal(const PatchMatchOptions& options,
                  const PatchMatch::Problem& problem);
  ~PatchMatchMetal();

  void Run();

  DepthMap GetDepthMap() const;
  NormalMap GetNormalMap() const;
  Mat<float> GetSelProbMap() const;
  std::vector<int> GetConsistentImageIdxs() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

int GetNumMetalDevices();

}  // namespace mvs
}  // namespace colmap
