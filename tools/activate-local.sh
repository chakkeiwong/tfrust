#!/usr/bin/env bash

# Source this file from the repository root to use the locally installed tools.
_tfrust_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export TFRUST_ROOT="${_tfrust_root}"
export PATH="${TFRUST_ROOT}/.tools/bin:${PATH}"
export CARGO_HOME="${TFRUST_ROOT}/.tools/cargo-home"
export UV_CACHE_DIR="${TFRUST_ROOT}/.tools/cache/uv"
export MAMBA_ROOT_PREFIX="${TFRUST_ROOT}/.tools/mamba"
unset _tfrust_root
