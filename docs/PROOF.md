# Proof of execution checklist

Peer graders need to see that the code ran on a GPU without building anything
themselves. Commit all of the following:

1. `data/run_log.txt` — produced automatically by `./run.sh`. It contains the
   GPU name, CUDA runtime and NPP versions, one line per processed image, and
   the aggregate timing summary.
2. `nvidia-smi` output:
       nvidia-smi > docs/nvidia-smi.txt
3. A screenshot of the lab terminal showing the build and the run summary
   (save as `docs/screenshot-run.png`).
4. A few example results from `data/output/` — keep the `_blur` and `_edges`
   pair for the same input so the before/after is visible. PGM is not previewable
   on GitHub, so also export two or three as PNG:
       python3 -c "from PIL import Image; import sys; [Image.open(p).save(p[:-4]+'.png') for p in sys.argv[1:]]" data/output/synth_00000_edges.pgm data/input/synth_00000.pgm
5. Keep the repository small: commit a representative subset of outputs, not all
   several hundred.
