#!/usr/bin/env bash
# Race leek against the other generators on a fresh Linux machine with an
# NVIDIA GPU and a CUDA install, such as a rented cloud GPU.
#
# Installs Rust and OpenCL, fetches honion and prefix32 into tools/, builds
# everything, lets the self-tuning tools tune once, then races.
#
# Usage: bench/race.sh [rounds] [seconds]
set -euo pipefail

rounds="${1:-2}"
seconds="${2:-30}"

lab="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
honion_url="https://github.com/Splinters-io/honion.git"
prefix32_url="https://github.com/0xROOTPLS/Prefix32/releases/download/v2.2.0/prefix32-v2.2.0-linux-x86_64"

echo "== gpu"
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv

echo "== installing rust"
if ! command -v cargo >/dev/null; then
    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null
fi
source "$HOME/.cargo/env"

echo "== installing opencl for prefix32"
apt-get update -qq >/dev/null
apt-get install -y -qq ocl-icd-libopencl1 >/dev/null

# NVIDIA's container runtime usually mounts this read-only already.
icd=/etc/OpenCL/vendors/nvidia.icd
if [ ! -e "$icd" ]; then
    mkdir -p "$(dirname "$icd")"
    echo "libnvidia-opencl.so.1" > "$icd"
fi

echo "== fetching honion and prefix32"
if [ ! -d "$lab/tools/honion" ]; then
    git clone --quiet --depth 1 "$honion_url" "$lab/tools/honion"
fi
mkdir -p "$lab/tools/prefix32"
curl -sSfL -o "$lab/tools/prefix32/prefix32" "$prefix32_url"
chmod +x "$lab/tools/prefix32/prefix32"

echo "== building"
cargo build --release --quiet --manifest-path "$lab/Cargo.toml"
cargo build --release --quiet --manifest-path "$lab/tools/honion/Cargo.toml"

echo "== tuning prefix32"
(cd "$lab/tools/prefix32" && ./prefix32 --gpu --bench 3 | tail -n 3) || echo "prefix32 could not run"

# An unreachable prefix, so this only tunes and then reports the plain rate.
echo "== tuning leek"
"$lab/target/release/leek" search \
    --prefix zzzzzzzzzzzz \
    --out "$(mktemp -d)" \
    --count 0 \
    --seconds 20

echo "== racing"
cd "$lab/bench"
"$lab/target/release/onion-bench" \
    --catalog tools.linux.toml \
    --rounds "$rounds" \
    --seconds "$seconds" \
    --warmup-seconds 10
