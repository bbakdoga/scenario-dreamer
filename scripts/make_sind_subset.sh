#!/usr/bin/env bash
set -euo pipefail

# Copy the first N sorted cached SiND scenes into a smaller subset directory.
#
# Usage:
#   scripts/make_sind_subset.sh /path/to/full_preprocess /path/to/subset_out 300

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 FULL_PREPROCESS_DIR SUBSET_OUT_DIR NUM_SCENES" >&2
  exit 2
fi

FULL_DIR="$1"
SUBSET_DIR="$2"
NUM_SCENES="$3"

mkdir -p "$SUBSET_DIR/train" "$SUBSET_DIR/val"

find "$FULL_DIR/train" -maxdepth 1 -type f | sort | head -n "$NUM_SCENES" | xargs -r -I{} cp "{}" "$SUBSET_DIR/train/"
find "$FULL_DIR/val" -maxdepth 1 -type f | sort | head -n "$NUM_SCENES" | xargs -r -I{} cp "{}" "$SUBSET_DIR/val/"

echo "Created subset at $SUBSET_DIR"
echo "train=$(find "$SUBSET_DIR/train" -maxdepth 1 -type f | wc -l)"
echo "val=$(find "$SUBSET_DIR/val" -maxdepth 1 -type f | wc -l)"
