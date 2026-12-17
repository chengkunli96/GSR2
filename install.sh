#!/usr/bin/env bash
# Run after installing PyTorch and the matching CUDA toolkit.
set -euo pipefail
cd "$(dirname "$0")"
rev=e5a030b3957c11bb70d893cbb74835065d87ee72
if [ ! -d gs_ir ]; then
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    if [ -n "${GSIR_ARCHIVE:-}" ]; then
        cp "$GSIR_ARCHIVE" "$tmp/source.tar.gz"
    else
        curl -fL --retry 3 "https://codeload.github.com/lzhnb/GS-IR/tar.gz/$rev" -o "$tmp/source.tar.gz"
    fi
    echo "d096a3835d83ec12e69a05c877456d47d052cc50bc5ae0f12a0fbe70f3f79bc7  $tmp/source.tar.gz" | sha256sum -c -
    tar -xzf "$tmp/source.tar.gz" -C "$tmp" "GS-IR-$rev"/{pbr,submodules,LICENSE}
    # CUDA 12 requires an explicit FLT_MAX declaration.
    sed -i '1i#include <cfloat>' "$tmp/GS-IR-$rev/submodules/simple-knn/simple_knn.cu"
    mv "$tmp/GS-IR-$rev" gs_ir
fi
python -m pip install --no-build-isolation ./gs_ir/submodules/{diff-gaussian-rasterization,simple-knn}
