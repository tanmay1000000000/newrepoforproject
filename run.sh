#!/usr/bin/env bash
# Build, make sure a dataset exists, process the whole batch, keep the log.
set -euo pipefail
cd "$(dirname "$0")"

INPUT_DIR="${INPUT_DIR:-data/input}"
OUTPUT_DIR="${OUTPUT_DIR:-data/output}"
MASK="${MASK:-5}"
GAMMA="${GAMMA:-0.75}"
LOG="data/run_log.txt"

mkdir -p bin "$INPUT_DIR" "$OUTPUT_DIR"

echo "[run.sh] building..."
make -s

if [ "$(find "$INPUT_DIR" -maxdepth 1 -iname '*.pgm' | wc -l)" -eq 0 ]; then
  echo "[run.sh] '$INPUT_DIR' is empty -> generating a 400-image synthetic dataset"
  python3 tools/prepare_data.py --synth 400 --out "$INPUT_DIR"
fi

COUNT=$(find "$INPUT_DIR" -maxdepth 1 -iname '*.pgm' | wc -l)
echo "[run.sh] $COUNT input images in $INPUT_DIR"

echo "[run.sh] processing (log -> $LOG)"
./bin/cudaBatchProcess \
  --input "$INPUT_DIR" \
  --output "$OUTPUT_DIR" \
  --mask "$MASK" \
  --gamma "$GAMMA" \
  --keep-blur 2>&1 | tee "$LOG"

echo "[run.sh] done. $(find "$OUTPUT_DIR" -maxdepth 1 -iname '*.pgm' | wc -l) files written to $OUTPUT_DIR"
