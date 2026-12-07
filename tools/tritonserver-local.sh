#!/usr/bin/env bash
set -eu
script=$(readlink -f -- "$0")
root=$(cd -- "$(dirname -- "$script")/.." && pwd)
server="$root/.tools/native/tritonserver"
deps="$root/.tools/native/triton-deps/usr"
export LD_LIBRARY_PATH="$deps/local/cuda-13.1/targets/x86_64-linux/lib:$deps/lib/x86_64-linux-gnu:$root/.tools/envs/rapids/lib:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$server/bin/tritonserver" --backend-directory="$server/backends" "$@"
