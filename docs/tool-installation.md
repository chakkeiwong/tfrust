# Local Rust migration tools

As of December 7, 2026, the tools in the [Poe migration study](tools.md) are present on this WSL2 laptop. Most live under the ignored project directory `.tools/`. The existing `tfgpu` environment supplies the private TensorFlow build. The table records the depth of each check. The cloud CLIs, coding assistants and NVIDIA MPS have separate execution limits.

~~~bash
cd ~/python/tfrust
source tools/activate-local.sh
cargo test --offline --locked
python3 tools/replay.py
~~~

Activation adds the project binaries to PATH and sets Cargo, uv and micromamba storage inside the project. It preserves the shell's Python interpreter. Use the explicit interpreters below for isolated packages. The optional bindings have their own [Cargo manifest and lockfile](../tools/native-bindings/Cargo.toml). The release Kalman/HMC worker builds without them.

| Tool and local installation | Executed check and scope |
|---|---|
| Rust and Cargo 1.100.1, Depyler 4.1.2, uv 0.13.13 and micromamba 2.10.0 under `.tools/bin` | Two Rust unit tests and seven reference replays passed. Depyler's typed scalar example compiled and ran. The generated TensorFlow matrix-vector example failed standalone Rust compilation. |
| Codex CLI 0.174.0 and Claude Code 2.1.289 on the existing PATH | Both returned versions. Codex implemented the POC. There was no comparative model trial. |
| `python2rust` 0.1.0, source `.tools/src/python2rust` at `6dbbb44`, environment `.tools/envs/python2rust` | The real CLI module loaded and printed its arguments offline. An actual translation sends source to a model provider and requires credentials. |
| TensorFlow 2.20.0-dev0+selfbuilt and TFP 0.25.0 in `~/miniconda3/envs/tfgpu`, Rust `tensorflow` 0.21.0 | The source BayesFilter and TFP supplied the numerical references. A native C process evaluated the exported BayesFilter GraphDef at two lengths. A Rust process loaded the private TensorFlow C ABI and ran a SavedModel matrix calculation. |
| tf2onnx 1.17.0, ONNX 1.22.0, ONNX Runtime 1.32.0, CPU TF 2.19.1 in `.tools/envs/onnx`, Rust `ort` 2.0.0-rc.15 | Converted a traced 2×3 input to an ONNX matrix-product graph, checked the model, and evaluated it using both Python and native Rust ORT on CPU. Both matched the reference. |
| PyTorch/LibTorch 2.11.0+cu128 in `.tools/envs/torch-cu128-site` and Rust `tch` 0.24.0 | The persistent CUDA installation shared a tensor with TensorFlow via DLPack on the laptop GPU. The native Rust binding linked to this LibTorch and verified the value and gradient of a sum of squares on CPU. Some shared libraries come from the existing conda environments. |
| Unix IPC, CUDA IPC, CUDA VMM, DLPack, streams and events | Pipes, Unix sockets and driver/framework APIs supply these mechanisms. The worker handles repeated requests. Shared GPU VMM mappings worked across two processes. Legacy CUDA IPC import failed twice with `CUDA_ERROR_INVALID_HANDLE`. GPU DLPack passed in one process with explicit stream synchronization. An asynchronous cross-process event/slot protocol remains a design. |
| UCX 1.21.1, UCXX and distributed-ucxx 0.52.00, Dask-CUDA 26.10.00 in `.tools/envs/rapids` | A Dask client scattered 256 host integers to a local Dask-CUDA worker using UCXX and returned the expected sum of 32640. WSL reported a CPU-affinity fallback. GPU-buffer transport and multihost performance were outside this check. |
| NVIDIA Triton Inference Server and HTTP client 2.75.0 under `.tools/native/tritonserver` and `.tools/envs/clients` | The real server loaded the CPU identity backend, became ready, returned all three submitted float values over loopback HTTP and shut down. The launcher uses private CUDA 13.1, CUPTI and DCGM libraries plus the RAPIDS OpenSSL. The archive's installed backend set does not include TensorFlow. |
| CUDA toolkit 12.9.86 in `.tools/envs/rapids`, Rust-CUDA at `3a82c35` in `.tools/src/rust-cuda`, nightly 2026-04-02 in `.tools/rustup` | Compiled the upstream Rust vector-add example and ran it on the GeForce RTX 5070 Ti Laptop GPU. The kernel launched, synchronized, copied its output back and printed a correct sample sum. The program prints one sum from its 100,000-element vectors. |
| QuantLib C++ 1.42.1 in `.tools/envs/quantlib`, QuantLib Python 1.44 in `.tools/envs/clients` | Compiled a C++ ACT/365F calculation and verified a value of 1 for a 365-day interval. Verified the separate Python package imports. These installations have different versions. |
| NVIDIA MPS control and server utilities in `.tools/native/mps/usr/bin` | The Linux control program printed its help. The package is 535.309.01 and the WSL host reports driver 621.14. MPS service operation is unverified. The trading deployment in the share excludes a system service. |
| Databricks CLI 1.30.0, Snowflake CLI 3.9.1 | After activation use `databricks version` and `snow --version`. Both ran locally. Account login, provisioning, cloud workload execution and billing were outside this installation. |

## Repeat the checks

The host-only PyTorch multiprocessing test also passed. A spawned child updated a shared CPU tensor in the parent, using the existing PyTorch 2.12.1+cpu environment. Reproduce it with `"$HOME/miniconda3/envs/mathdevmcp-backends/bin/python" .tools/native/check_torch_mp.py`.

From the project root, the first three commands use CPU. The GPU and loopback commands need an execution context with access to the WSL GPU and local sockets. Both server checks create temporary local services and stop them on exit.

~~~bash
python3 tools/check_depyler.py
.tools/envs/onnx/bin/python tools/check_onnx_runtime.py
bash tools/check_native_bindings.sh

"$HOME/miniconda3/envs/tfgpu/bin/python" tools/check_dlpack.py --gpu --torch-site .tools/envs/torch-cu128-site
timeout 30 target/cuda_ipc vmm
bash tools/rust-cuda-local.sh run --offline --locked -p vecadd -j 2
.tools/envs/clients/bin/python tools/check_triton.py
.tools/envs/rapids/bin/python tools/check_dask_ucxx.py

.tools/native/quantlib-check/date
databricks version
snow --version
~~~

To inspect the assistant CLI without sending code, launch it from its own log directory. It creates a local log even when invoked with help.

~~~bash
(cd "$TFRUST_ROOT/.tools/logs" && "$TFRUST_ROOT/.tools/envs/python2rust/bin/python" -m python2rust.main --help)
~~~

The [original numerical run](plans/first-port-result.md) records the models and tolerances. Native binding output, Triton inference, the Dask round trip and the GPU kernel output are under `.tools/logs/`. These are installation and numerical smoke checks. No latency percentile or cloud cost was measured.
