// =============================================================================
//  CUDA at Scale - Independent Project
//  Batch image processing pipeline for large image collections.
//
//  For every image in an input directory the following runs on the GPU:
//    1. NPP library call : nppiFilterBoxBorder_8u_C1R  (box / mean denoise)
//    2. Custom CUDA kernel: Sobel gradient magnitude    (edge detection)
//    3. Custom CUDA kernel: gamma correction            (contrast shaping)
//
//  All pixel work happens on the device; the host only performs file I/O.
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <dirent.h>
#include <sys/stat.h>

#include <cuda_runtime.h>
#include <npp.h>

#include "pgm.h"

// ---------------------------------------------------------------- error checks

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err__ = (call);                                                \
    if (err__ != cudaSuccess) {                                                \
      std::fprintf(stderr, "[CUDA ERROR] %s:%d  %s\n", __FILE__, __LINE__,     \
                   cudaGetErrorString(err__));                                 \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

#define NPP_CHECK(call)                                                        \
  do {                                                                         \
    NppStatus st__ = (call);                                                   \
    if (st__ != NPP_SUCCESS) {                                                 \
      std::fprintf(stderr, "[NPP ERROR] %s:%d  status=%d\n", __FILE__,         \
                   __LINE__, static_cast<int>(st__));                          \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

// --------------------------------------------------------------- CUDA kernels

__device__ __forceinline__ int tapClamped(const unsigned char *src, int pitch,
                                          int width, int height, int x, int y) {
  x = min(max(x, 0), width - 1);
  y = min(max(y, 0), height - 1);
  return static_cast<int>(src[static_cast<size_t>(y) * pitch + x]);
}

// Sobel gradient magnitude, clamped border handling, one thread per pixel.
__global__ void sobelMagnitudeKernel(const unsigned char *src, int srcPitch,
                                     unsigned char *dst, int dstPitch,
                                     int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  const int tl = tapClamped(src, srcPitch, width, height, x - 1, y - 1);
  const int tc = tapClamped(src, srcPitch, width, height, x, y - 1);
  const int tr = tapClamped(src, srcPitch, width, height, x + 1, y - 1);
  const int ml = tapClamped(src, srcPitch, width, height, x - 1, y);
  const int mr = tapClamped(src, srcPitch, width, height, x + 1, y);
  const int bl = tapClamped(src, srcPitch, width, height, x - 1, y + 1);
  const int bc = tapClamped(src, srcPitch, width, height, x, y + 1);
  const int br = tapClamped(src, srcPitch, width, height, x + 1, y + 1);

  const int gx = (tr + 2 * mr + br) - (tl + 2 * ml + bl);
  const int gy = (bl + 2 * bc + br) - (tl + 2 * tc + tr);

  const int magnitude = static_cast<int>(sqrtf(static_cast<float>(gx * gx + gy * gy)));
  dst[static_cast<size_t>(y) * dstPitch + x] =
      static_cast<unsigned char>(min(magnitude, 255));
}

// In-place gamma correction: out = 255 * (in/255)^gamma.
__global__ void gammaCorrectKernel(unsigned char *img, int pitch, int width,
                                   int height, float gamma) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  const size_t idx = static_cast<size_t>(y) * pitch + x;
  const float normalized = static_cast<float>(img[idx]) * (1.0f / 255.0f);
  const float corrected = __powf(normalized, gamma) * 255.0f + 0.5f;
  img[idx] = static_cast<unsigned char>(fminf(fmaxf(corrected, 0.0f), 255.0f));
}

// ----------------------------------------------------------------- host helpers

static bool hasExtension(const std::string &name, const char *ext) {
  const size_t n = std::strlen(ext);
  if (name.size() <= n) return false;
  std::string tail = name.substr(name.size() - n);
  for (size_t i = 0; i < tail.size(); ++i) {
    tail[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(tail[i])));
  }
  return tail == ext;
}

static std::vector<std::string> listImages(const std::string &dir) {
  std::vector<std::string> files;
  DIR *handle = opendir(dir.c_str());
  if (!handle) return files;
  struct dirent *entry = NULL;
  while ((entry = readdir(handle)) != NULL) {
    const std::string name(entry->d_name);
    if (name == "." || name == "..") continue;
    if (hasExtension(name, ".pgm")) files.push_back(name);
  }
  closedir(handle);
  std::sort(files.begin(), files.end());
  return files;
}

static std::string stemOf(const std::string &filename) {
  const size_t dot = filename.find_last_of('.');
  return dot == std::string::npos ? filename : filename.substr(0, dot);
}

static void printUsage(const char *argv0) {
  std::printf(
      "Usage: %s [options]\n"
      "  --input  <dir>   directory of 8-bit .pgm images   (default data/input)\n"
      "  --output <dir>   directory for processed results   (default data/output)\n"
      "  --mask   <n>     NPP box filter size, odd         (default 5)\n"
      "  --gamma  <f>     gamma exponent for the custom kernel (default 0.75)\n"
      "  --limit  <n>     process at most n images, 0 = all (default 0)\n"
      "  --keep-blur      also write the NPP box-filtered intermediate\n"
      "  --help           show this message\n",
      argv0);
}

// ------------------------------------------------------------------------ main

int main(int argc, char **argv) {
  std::string inputDir = "data/input";
  std::string outputDir = "data/output";
  int maskSize = 5;
  float gamma = 0.75f;
  int limit = 0;
  bool keepBlur = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--input" && i + 1 < argc) {
      inputDir = argv[++i];
    } else if (arg == "--output" && i + 1 < argc) {
      outputDir = argv[++i];
    } else if (arg == "--mask" && i + 1 < argc) {
      maskSize = std::atoi(argv[++i]);
    } else if (arg == "--gamma" && i + 1 < argc) {
      gamma = static_cast<float>(std::atof(argv[++i]));
    } else if (arg == "--limit" && i + 1 < argc) {
      limit = std::atoi(argv[++i]);
    } else if (arg == "--keep-blur") {
      keepBlur = true;
    } else if (arg == "--help" || arg == "-h") {
      printUsage(argv[0]);
      return EXIT_SUCCESS;
    } else {
      std::fprintf(stderr, "Unknown or incomplete option: %s\n", arg.c_str());
      printUsage(argv[0]);
      return EXIT_FAILURE;
    }
  }

  if (maskSize < 1) maskSize = 1;
  if (maskSize % 2 == 0) ++maskSize;  // NPP box filter wants an odd mask

  // ---- device banner (also serves as proof-of-execution in the run log) ----
  int deviceCount = 0;
  CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
  if (deviceCount == 0) {
    std::fprintf(stderr, "No CUDA-capable device found.\n");
    return EXIT_FAILURE;
  }
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

  const NppLibraryVersion *nppVersion = nppGetLibVersion();
  int runtimeVersion = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&runtimeVersion));

  std::printf("=====================================================\n");
  std::printf(" CUDA at Scale - batch image processing (NPP + kernels)\n");
  std::printf("=====================================================\n");
  std::printf("GPU            : %s (SM %d.%d, %d SMs)\n", prop.name, prop.major,
              prop.minor, prop.multiProcessorCount);
  std::printf("CUDA runtime   : %d.%d\n", runtimeVersion / 1000,
              (runtimeVersion % 1000) / 10);
  std::printf("NPP version    : %d.%d.%d\n", nppVersion->major, nppVersion->minor,
              nppVersion->build);
  std::printf("Input dir      : %s\n", inputDir.c_str());
  std::printf("Output dir     : %s\n", outputDir.c_str());
  std::printf("Box mask       : %dx%d\n", maskSize, maskSize);
  std::printf("Gamma          : %.3f\n", static_cast<double>(gamma));
  std::printf("-----------------------------------------------------\n");

  std::vector<std::string> files = listImages(inputDir);
  if (files.empty()) {
    std::fprintf(stderr,
                 "No .pgm images found in '%s'.\n"
                 "Populate it first, e.g.:\n"
                 "  python3 tools/prepare_data.py --from <dir-of-images> --out %s\n"
                 "  python3 tools/prepare_data.py --synth 400 --out %s\n",
                 inputDir.c_str(), inputDir.c_str(), inputDir.c_str());
    return EXIT_FAILURE;
  }
  if (limit > 0 && static_cast<int>(files.size()) > limit) {
    files.resize(static_cast<size_t>(limit));
  }
  mkdir(outputDir.c_str(), 0775);

  cudaEvent_t startEvent, stopEvent;
  CUDA_CHECK(cudaEventCreate(&startEvent));
  CUDA_CHECK(cudaEventCreate(&stopEvent));

  size_t processed = 0;
  size_t failed = 0;
  double totalGpuMs = 0.0;
  double slowestMs = 0.0;
  unsigned long long totalPixels = 0ULL;
  std::string slowestName;

  std::vector<unsigned char> hostIn;
  std::vector<unsigned char> hostOut;

  for (size_t i = 0; i < files.size(); ++i) {
    const std::string inPath = inputDir + "/" + files[i];
    int width = 0;
    int height = 0;
    if (!pgm::read(inPath, hostIn, width, height)) {
      std::fprintf(stderr, "[skip] unreadable or non-8-bit PGM: %s\n", inPath.c_str());
      ++failed;
      continue;
    }

    int srcPitch = 0;
    int blurPitch = 0;
    int dstPitch = 0;
    Npp8u *devSrc = nppiMalloc_8u_C1(width, height, &srcPitch);
    Npp8u *devBlur = nppiMalloc_8u_C1(width, height, &blurPitch);
    Npp8u *devDst = nppiMalloc_8u_C1(width, height, &dstPitch);
    if (!devSrc || !devBlur || !devDst) {
      std::fprintf(stderr, "[skip] device allocation failed for %s (%dx%d)\n",
                   files[i].c_str(), width, height);
      if (devSrc) nppiFree(devSrc);
      if (devBlur) nppiFree(devBlur);
      if (devDst) nppiFree(devDst);
      ++failed;
      continue;
    }

    CUDA_CHECK(cudaEventRecord(startEvent, 0));

    CUDA_CHECK(cudaMemcpy2D(devSrc, static_cast<size_t>(srcPitch), &hostIn[0],
                            static_cast<size_t>(width), static_cast<size_t>(width),
                            static_cast<size_t>(height), cudaMemcpyHostToDevice));

    // --- stage 1: NPP box filter -------------------------------------------
    const NppiSize roi = {width, height};
    const NppiPoint srcOffset = {0, 0};
    const NppiSize mask = {maskSize, maskSize};
    const NppiPoint anchor = {maskSize / 2, maskSize / 2};
    NPP_CHECK(nppiFilterBoxBorder_8u_C1R(devSrc, srcPitch, roi, srcOffset, devBlur,
                                         blurPitch, roi, mask, anchor,
                                         NPP_BORDER_REPLICATE));

    // --- stage 2 + 3: custom kernels ---------------------------------------
    const dim3 block(16, 16);
    const dim3 grid((width + block.x - 1) / block.x,
                    (height + block.y - 1) / block.y);
    sobelMagnitudeKernel<<<grid, block>>>(devBlur, blurPitch, devDst, dstPitch,
                                          width, height);
    CUDA_CHECK(cudaGetLastError());
    gammaCorrectKernel<<<grid, block>>>(devDst, dstPitch, width, height, gamma);
    CUDA_CHECK(cudaGetLastError());

    hostOut.assign(static_cast<size_t>(width) * static_cast<size_t>(height), 0);
    CUDA_CHECK(cudaMemcpy2D(&hostOut[0], static_cast<size_t>(width), devDst,
                            static_cast<size_t>(dstPitch), static_cast<size_t>(width),
                            static_cast<size_t>(height), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventRecord(stopEvent, 0));
    CUDA_CHECK(cudaEventSynchronize(stopEvent));
    float elapsedMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, startEvent, stopEvent));

    const std::string stem = stemOf(files[i]);
    if (!pgm::write(outputDir + "/" + stem + "_edges.pgm", hostOut, width, height)) {
      std::fprintf(stderr, "[warn] could not write output for %s\n", files[i].c_str());
    }

    if (keepBlur) {
      std::vector<unsigned char> blurHost(
          static_cast<size_t>(width) * static_cast<size_t>(height), 0);
      CUDA_CHECK(cudaMemcpy2D(&blurHost[0], static_cast<size_t>(width), devBlur,
                              static_cast<size_t>(blurPitch), static_cast<size_t>(width),
                              static_cast<size_t>(height), cudaMemcpyDeviceToHost));
      pgm::write(outputDir + "/" + stem + "_blur.pgm", blurHost, width, height);
    }

    nppiFree(devSrc);
    nppiFree(devBlur);
    nppiFree(devDst);

    ++processed;
    totalGpuMs += elapsedMs;
    totalPixels += static_cast<unsigned long long>(width) *
                   static_cast<unsigned long long>(height);
    if (elapsedMs > slowestMs) {
      slowestMs = elapsedMs;
      slowestName = files[i];
    }

    std::printf("[%4zu/%4zu] %-40s %5dx%-5d  %7.3f ms\n", i + 1, files.size(),
                files[i].c_str(), width, height, static_cast<double>(elapsedMs));
  }

  CUDA_CHECK(cudaEventDestroy(startEvent));
  CUDA_CHECK(cudaEventDestroy(stopEvent));

  const double megaPixels = static_cast<double>(totalPixels) / 1.0e6;
  std::printf("-----------------------------------------------------\n");
  std::printf("Images processed      : %zu\n", processed);
  std::printf("Images skipped        : %zu\n", failed);
  std::printf("Total pixels          : %.2f MPix\n", megaPixels);
  std::printf("Total GPU time        : %.3f ms\n", totalGpuMs);
  if (processed > 0) {
    std::printf("Mean per image        : %.3f ms\n",
                totalGpuMs / static_cast<double>(processed));
    std::printf("Slowest image         : %s (%.3f ms)\n", slowestName.c_str(), slowestMs);
  }
  if (totalGpuMs > 0.0) {
    std::printf("Throughput            : %.2f MPix/s\n", megaPixels / (totalGpuMs / 1000.0));
  }
  std::printf("=====================================================\n");

  return (processed > 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
