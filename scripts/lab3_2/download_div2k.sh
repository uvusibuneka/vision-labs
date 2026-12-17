#!/usr/bin/env bash
set -euo pipefail

dest="${1:-data/lab3_2/div2k}"
mkdir -p "$dest"

if [ ! -d "$dest/DIV2K_valid_HR" ]; then
    wget -c -O "$dest/DIV2K_valid_HR.zip" \
        https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip
    unzip -q -o "$dest/DIV2K_valid_HR.zip" -d "$dest"
fi

echo "DIV2K validation images are ready: $dest/DIV2K_valid_HR"
