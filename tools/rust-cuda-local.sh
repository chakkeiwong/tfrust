#!/usr/bin/env bash
# Run the upstream Rust-CUDA crate with its own compiler and the local CUDA SDK.
set -eu
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
prefix="$root/.tools"
export RUSTUP_HOME="$prefix/rustup" RUSTUP_TOOLCHAIN=nightly-2026-04-02
export CARGO_HOME="$prefix/cargo-home"
export CUDA_PATH="$prefix/envs/rapids/targets/x86_64-linux"
export CUDA_ROOT="$CUDA_PATH" CUDA_HOME="$CUDA_PATH" CUDA_LIBRARY_PATH=/usr/lib/wsl/lib
export LIBCLANG_PATH="$prefix/envs/onnx/lib/python3.11/site-packages/clang/native"
export PATH="$prefix/nightly-cargo/bin:$prefix/envs/rapids/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$CUDA_PATH/nvvm/lib64:/usr/lib/wsl/lib:$CUDA_PATH/lib"
export LIBRARY_PATH="/usr/lib/wsl/lib:$CUDA_PATH/lib"
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export CPATH="$prefix/native/cuda-profiler/usr/local/cuda-12.9/targets/x86_64-linux/include"
export BINDGEN_EXTRA_CLANG_ARGS="-I$CPATH -I$(gcc -print-file-name=include)"
unset CFLAGS CXXFLAGS LDFLAGS
cd "$prefix/src/rust-cuda"
exec cargo "$@"
