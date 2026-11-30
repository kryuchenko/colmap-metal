# COLMAP with Metal (Apple GPUs)

Unofficial fork of COLMAP 4.2.1. It adds GPU stages for Apple Silicon that upstream only provides through CUDA/HIP or OpenGL:

- `patch_match_stereo`: PatchMatch multi-view stereo (photometric and geometric).
- SIFT feature extraction (a port of the VLFeat CPU code path).
- SIFT brute-force matching, including guided matching.

Bundle adjustment still runs on the CPU.

## Build

```bash
brew install cmake boost eigen openimageio glog gflags suite-sparse ceres-solver sqlite cgal faiss libomp
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DMETAL_ENABLED=ON -DCUDA_ENABLED=OFF \
  -DGUI_ENABLED=OFF -DOPENGL_ENABLED=OFF -DONNX_ENABLED=OFF -DFETCH_FAISS=OFF \
  -DIPO_ENABLED=OFF -DOpenMP_ROOT=/opt/homebrew/opt/libomp
make -j8
```

Shaders are compiled at run time, so Xcode is not required.
GPU use is off by default: pass `--FeatureExtraction.use_gpu 1` and `--FeatureMatching.use_gpu 1`.
Affine shape estimation and domain size pooling still use the CPU extractor.

## What was tested

Apple M5 Max, macOS 27, one machine only.

- Extraction, 8 images of 4K: 46,939 keypoints against 46,938 from the CPU extractor (first octave 0) and
  114,820 against 114,818 (first octave -1). Every keypoint has a counterpart, median position difference 0 px,
  descriptor distance 1.2-1.3 at the 95th percentile (norm 512). Whole command: 0.7 s against 2.1 s, and 1.0 s
  against 6.2 s, with 14 CPU threads.
- Matching, 28 pairs of 4K images with about 5,900 features each, same database as the
  exact CPU brute-force matcher: 39,324 of 39,522 verified matches are identical.
- Stereo, synthetic scene with known depth, 9 views of 640x400: median depth error 0.03 % of the
  distance, 96-99 % of the pixels within 0.5 %. Median normal error 1.7-2.4 degrees, but the 90th
  percentile is about 20-26 degrees.

## Known limits

- Not compared against the CUDA implementation. Random numbers differ, so results are not bit-identical.
- No unit tests were added, and upstream tests were not run.
- `automatic_reconstructor` does not use the Metal stereo.
- One GPU only; the number of source images is compiled into the shader.
