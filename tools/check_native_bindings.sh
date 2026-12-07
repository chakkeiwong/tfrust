#!/usr/bin/env bash
# Run the independently linked Rust runtimes on the matrix example.
set -eu
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
prefix="$root/.tools"
tf_prefix="${TFRUST_TF_PREFIX:-$HOME/miniconda3/envs/tfgpu}"
tf_lib="$tf_prefix/lib/python3.11/site-packages/tensorflow"
torch_lib="$prefix/envs/torch-cu128-site/torch/lib"
ort_lib="$prefix/envs/onnx/lib/python3.11/site-packages/onnxruntime/capi/libonnxruntime.so.1.32.0"
export CUDA_VISIBLE_DEVICES=-1 TF_CPP_MIN_LOG_LEVEL=3
export PATH="$prefix/bin:/usr/bin:/bin" CARGO_HOME="$prefix/cargo-home"
export LIBTORCH="${torch_lib%/lib}" CARGO_TARGET_DIR="$prefix/native/bindings-target"
export CC=/usr/bin/gcc CXX=/usr/bin/g++
unset CFLAGS CXXFLAGS LDFLAGS
cargo build --offline --locked --manifest-path "$root/tools/native-bindings/Cargo.toml" --all-features -j 2
"$prefix/envs/onnx/bin/python" "$root/tools/check_onnx_runtime.py" --export-dir "$prefix/native/gram"
"$CARGO_TARGET_DIR/debug/check-ort" "$ort_lib" "$prefix/native/gram/gram.onnx"
TENSORFLOW_DIR="$prefix/native/tensorflow" LD_LIBRARY_PATH="$tf_lib:$tf_prefix/lib" \
    "$CARGO_TARGET_DIR/debug/check-tensorflow" "$prefix/native/gram/saved_model"
LD_LIBRARY_PATH="$torch_lib:$tf_prefix/lib" "$CARGO_TARGET_DIR/debug/check-tch"
