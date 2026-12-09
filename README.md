# CUDA at Scale — Batch Image Processing with NPP and Custom Kernels

A GPU-accelerated batch image-processing pipeline built with **CUDA**, the
**NVIDIA Performance Primitives (NPP)** library, and custom CUDA kernels. The
program processes a collection of images on the GPU and reports per-image and
aggregate execution timings.

## Quick start

```bash
make                 # build -> bin/cudaBatchProcess
./run.sh              # prepare data if needed, process the batch, write data/run_log.txt
```

If `data/input/` is empty, `run.sh` generates a 400-image dataset automatically
so the pipeline has a batch to process.

## GPU processing pipeline

Each image passes through three GPU stages; the host handles file input and
output.

| Stage | Operation | Implementation |
|---|---|---|
| 1 | 5×5 box (mean) filter, replicated border | `nppiFilterBoxBorder_8u_C1R` — **NPP library** |
| 2 | Sobel gradient magnitude, clamped border | `sobelMagnitudeKernel` — **custom CUDA kernel** |
| 3 | Gamma correction (contrast shaping) | `gammaCorrectKernel` — **custom CUDA kernel** |

Device memory is allocated with `nppiMalloc_8u_C1` for pitch-aligned buffers,
and transfers use `cudaMemcpy2D`. CUDA events measure the full per-image GPU
section, including upload, processing stages, and download.

## Data

The batch requirement can be met with either many small images or fewer large
images. The following commands generate synthetic datasets:

```bash
# Hundreds of small images (default: 400 x 128x128)
python3 tools/prepare_data.py --synth 400 --out data/input --size 128

# Tens of large images (e.g. 24 x 2048x2048)
python3 tools/prepare_data.py --synth 24 --out data/input --size 2048

# Or convert an existing image dataset
python3 tools/prepare_data.py --from /path/to/images --out data/input --max-dim 2048
```

The `--from` option walks a directory tree, converts JPG/PNG/BMP/TIF/GIF files
to 8-bit grayscale PGM, and can optionally downscale them. Image I/O uses a
self-contained PGM reader/writer, so the project builds with the CUDA toolkit
without requiring FreeImage or OpenCV.

## Usage

```text
./bin/cudaBatchProcess [options]
  --input  <dir>   directory of 8-bit .pgm images   (default data/input)
  --output <dir>   directory for processed results   (default data/output)
  --mask   <n>     NPP box filter size, odd          (default 5)
  --gamma  <f>     gamma exponent for custom kernel  (default 0.75)
  --limit  <n>     process at most n images, 0 = all (default 0)
  --keep-blur      also write the NPP box-filtered intermediate
```

For each input file such as `foo.pgm`, the program writes `foo_edges.pgm` to
the output directory. With `--keep-blur`, it also writes `foo_blur.pgm`.

## Output and execution log

`run.sh` saves the console output to `data/run_log.txt`. The log records the GPU
name, CUDA runtime and NPP versions, per-image dimensions and GPU timings, and
a summary containing total pixels, total GPU time, mean time per image, and
throughput in MPix/s. The log and sample processed images in `data/output/`
can be used to inspect a run.

## Project layout

```text
.
├── bin/                     built executable
├── data/
│   ├── input/               input images (.pgm)
│   ├── output/              processed results
│   └── run_log.txt          execution log
├── docs/PROOF.md            execution-evidence notes
├── src/
│   ├── main.cu              pipeline, NPP call, custom kernels, timing
│   └── pgm.h                dependency-free PGM reader/writer
├── tools/prepare_data.py    dataset generator / converter
├── INSTALL
├── Makefile
├── run.sh
└── SUBMISSION.md            project description
```

## Build notes

The project is intended to be built with the CUDA toolkit and NPP (including
libraries such as `-lnppif`, `-lnppisu`, and `-lnppc`). If CUDA is installed in
a non-standard location, specify it with `make CUDA_PATH=/opt/cuda`. If an older
`nvcc` rejects the architecture list, try `make GENCODE=`.
