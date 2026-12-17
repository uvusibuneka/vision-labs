#!/usr/bin/env bash
set -euo pipefail

dest="${1:-weights}"
mkdir -p "$dest"
base="https://huggingface.co/camenduru/SUPIR/resolve/main"

if [ ! -f "$dest/SUPIR-v0Q.ckpt" ]; then
    wget -c -O "$dest/SUPIR-v0Q.ckpt" "$base/SUPIR-v0Q.ckpt"
fi
if [ ! -f "$dest/sd_xl_base_1.0_0.9vae.safetensors" ]; then
    wget -c -O "$dest/sd_xl_base_1.0_0.9vae.safetensors" "$base/sd_xl_base_1.0_0.9vae.safetensors"
fi

echo "weights are ready in $dest"
