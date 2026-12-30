#!/usr/bin/env bash
set -euo pipefail

# Reproducible build script for Artemis-Strata (sm_60 / Tesla P100, CUDA 12.9)
# Pins upstream Strata and P100-Strata-Special-Kernels commits, applies patches/artemis-strata-p100-full.patch,
# and builds the strata-nemochonk binary.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORK_DIR="${WORK_DIR:-$REPO_ROOT/build-work}"
SRC_DIR="$WORK_DIR/src-nemochonk"
CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda-12.9}"
JOBS="${JOBS:-$(nproc)}"

STRATA_COMMIT="60ae5d102c20aa51bde0eeb77ab4cb21d935973b"
P100_KERNELS_COMMIT="7d98917f4b4cab8e732bfff3dfde3a57f7faa1a7"

mkdir -p "$WORK_DIR"

if [[ ! -d "$WORK_DIR/Strata" ]]; then
    git clone https://github.com/Niko1221/Strata.git "$WORK_DIR/Strata"
fi
git -C "$WORK_DIR/Strata" checkout --detach "$STRATA_COMMIT"

if [[ ! -d "$WORK_DIR/P100-Strata-Special-Kernels" ]]; then
    git clone https://github.com/zzzprojectpage/P100-Strata-Special-Kernels.git "$WORK_DIR/P100-Strata-Special-Kernels"
fi
git -C "$WORK_DIR/P100-Strata-Special-Kernels" checkout --detach "$P100_KERNELS_COMMIT"

echo "Preparing source tree at $SRC_DIR ..."
rm -rf "$SRC_DIR"
cp -a "$WORK_DIR/Strata" "$SRC_DIR"

# Overlay Dec29 Update nemochonk engine from P100-Strata-Special-Kernels if present
if [[ -d "$WORK_DIR/P100-Strata-Special-Kernels/Dec29 Update" ]]; then
    echo "NOTE: Verify Dec29 Update overlay path against your local checkout of $P100_KERNELS_COMMIT."
fi

echo "Applying Artemis-Strata combined patch (b0eee98..15eedb0) ..."
git -C "$SRC_DIR" apply --check "$REPO_ROOT/patches/artemis-strata-p100-full.patch"
git -C "$SRC_DIR" apply "$REPO_ROOT/patches/artemis-strata-p100-full.patch"

echo "Configuring & building strata-nemochonk for sm_60 ..."
cmake -S "$SRC_DIR" -B "$SRC_DIR/build-sm60" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=60 \
    -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" \
    -DCUDAToolkit_ROOT="$CUDA_ROOT"
cmake --build "$SRC_DIR/build-sm60" -j "$JOBS" --target strata-nemochonk

echo "Built binary: $SRC_DIR/build-sm60/nemochonk/strata-nemochonk"
sha256sum "$SRC_DIR/build-sm60/nemochonk/strata-nemochonk"
