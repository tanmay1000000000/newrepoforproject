# Short description (paste into the Coursera submission box)

This project implements a GPU batch image-processing pipeline in CUDA C++ that
processes hundreds of images in a single run. For each image the program runs
three GPU stages: a 5x5 box/mean filter using the CUDA NPP library
(nppiFilterBoxBorder_8u_C1R), a hand-written Sobel gradient-magnitude kernel for
edge detection, and a hand-written gamma-correction kernel for contrast shaping.
The host performs only file I/O; all pixel computation happens on the device.

Device buffers are allocated with nppiMalloc_8u_C1 for pitch-aligned access and
transferred with cudaMemcpy2D. CUDA events time the complete per-image GPU
section, and the program reports per-image timings plus aggregate statistics:
image count, total megapixels, total and mean GPU time, and throughput in
MPix/s. Image I/O uses a small self-contained PGM reader/writer, so the project
builds with nothing but the CUDA toolkit — no FreeImage or OpenCV dependency.

The repository includes a dataset tool (tools/prepare_data.py) that either
converts an existing image collection to 8-bit grayscale PGM or generates a
procedural dataset, so the batch-size requirement can be met with hundreds of
small images or tens of large ones. Build with `make` and run the whole batch
with `./run.sh`, which writes the console log to data/run_log.txt as proof of
execution; processed outputs are committed in data/output/.

