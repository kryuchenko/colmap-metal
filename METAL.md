# COLMAP with Metal (Apple GPUs)

Unofficial fork of COLMAP 4.2.1. It adds two GPU stages for Apple Silicon that upstream only provides through CUDA/HIP or OpenGL:

- `patch_match_stereo`: PatchMatch multi-view stereo (photometric and geometric).
- SIFT brute-force matching, including guided matching.

Feature extraction and bundle adjustment still run on the CPU.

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
Feature extraction needs `--FeatureExtraction.use_gpu 0`.
Use `--FeatureMatching.use_gpu 1` to match on the GPU.

## What was tested

Apple M5 Max, macOS 27, one machine only.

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
