#!/usr/bin/env bash
set -euo pipefail

root="${1:-.}"
supir_dir="${SUPIR_DIR:-$root/third_party/SUPIR}"

if [ ! -d "$supir_dir/.git" ]; then
    mkdir -p "$(dirname "$supir_dir")"
    git clone --depth 1 https://github.com/Fanghua-Yu/SUPIR.git "$supir_dir"
fi

cat > "$supir_dir/CKPT_PTH.py" <<'EOF'
LLAVA_CLIP_PATH = None
LLAVA_MODEL_PATH = None
SDXL_CLIP1_PATH = None
SDXL_CLIP2_CKPT_PTH = None
EOF

echo "SUPIR is ready: $supir_dir"
echo "CLIP encoders will be downloaded from Hugging Face on first run."
