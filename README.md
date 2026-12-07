# tfrust

tfrust is a Rust translation tool for machine learning projects.

[Product proposal (PDF)](docs/proposal/product-proposal.pdf) · [LaTeX source](docs/proposal/product-proposal.tex) · [Local installations and verification commands](docs/tool-installation.md)

A standalone Rust worker evaluates a scalar BayesFilter Kalman likelihood and uses its gradient in a TensorFlow Probability–style HMC transition. The executable runs with the Linux system libraries. The development tools can compare it with the actual Python implementations, replay saved answers, transpile two small examples, and exercise CPU and GPU memory sharing.

## Run the first port

On this checkout, the Rust compiler, Cargo, Depyler and Cargo cache are under the ignored `.tools/` directory. In a fresh checkout, a standard Rust installation is sufficient to build the worker. The Python replay client needs only the standard library.

```bash
export PATH="$PWD/.tools/bin:$PATH"
export CARGO_HOME="$PWD/.tools/cargo-home"
cargo test --locked
cargo build --release --locked
python3 tools/replay.py
```

The replay sends four filter requests and three HMC requests to a single process. It compares all returned numbers with the saved reference, sends a malformed request, then runs a transition with fresh native random draws and replays it. To repeat the comparison against the live libraries, use the `tfgpu` Python interpreter. The reference checkout defaults to the sibling `../BayesFilter` and can be selected with `--bayesfilter-root`.

```bash
python3 tools/check_reference.py
python3 tools/check_tf_runtime.py
```

The second command traces the original dense BayesFilter likelihood and runs the graph in a separate C executable linked to the private TensorFlow libraries. This exercises the deployment option allowed later in the Poe conversation. Both comparisons intentionally hide GPUs. Use `--write-fixtures` on the first command to replace the snapshot after a successful comparison. [Reference cases](fixtures/first-port.json) · [Poe discussion](https://poe.com/s/f39bwK53WtqZspv87A1r)

## Call the worker

Each line of UTF-8 JSON on stdin receives one flushed JSON reply on stdout. Requests run sequentially and EOF closes the worker. This is a local development protocol for small numerical examples.

```bash
printf '%s\n' '{"v":1,"op":"kalman","model":{"initial_mean":1,"initial_variance":2,"transition":0.5,"process_variance":0.5,"loading":1,"observation_variance":1},"offsets":[0.5,-1],"observations":[1,null]}' | target/release/tfrust
```

The filtered means in this example are `[1.5, 1.25]` and the variances are `[0.5, 0.625]`. The filter predicts before the first observation. A JSON `null` advances the state and contributes zero measurement log likelihood. `jitter` defaults to zero and, when supplied, adds to the observation variance.

| Operation | Additional request fields | Returned in `ok` |
|---|---|---|
| `kalman` | `offsets: [transition_offset, observation_offset]` | Log likelihood, its two offset derivatives, filtered mean and variance at every date |
| `hmc` | `state` in the same order, positive `step_size` and `steps`. Optional `draws: {"momentum":[p0,p1],"uniform":u}` with `0 ≤ u < 1` | Proposed position, final momentum, proposed log density and gradient, raw log acceptance ratio, decision, returned state and draws |

The HMC target uses independent standard normal priors on the two offsets and an identity mass matrix. The worker generates fresh standard normal momenta and a uniform draw when `draws` is omitted. An invalid request or a nonfinite numerical result returns an `error` and the next request can proceed. The POC covers one state, one observation per date, time-invariant coefficients and fixed-length HMC. Multivariate filters, covariance-parameter derivatives, adaptation, batching and GPU execution of the numerical algorithms remain open.

## Reproduce the tool probes

```bash
python3 tools/check_depyler.py
python3 tools/check_dlpack.py
python3 tools/check_dlpack.py --torch-site "$HOME/miniconda3/envs/mathdevmcp-backends/lib/python3.11/site-packages"
python3 tools/check_dlpack.py --gpu
python3 tools/check_dlpack.py --gpu --torch-site .tools/envs/torch-cu128-site
```

The CPU DLPack check uses TensorFlow and NumPy. Use `--torch` when a compatible PyTorch is on the same interpreter's module path, or `--torch-site` with a compatible installation. The GPU commands require a visible GPU. The last command uses the persistent PyTorch CUDA build under `.tools/envs/torch-cu128-site`. On a different host, supply its CUDA-enabled PyTorch path. The Depyler command reports success or failure at transpilation, standalone Rust compilation, and execution. Use `--keep DIRECTORY` to inspect the generated code. See [local tool installation paths and entry points](docs/tool-installation.md) for the persistent suite.

The Linux CUDA IPC probe needs a C++17 compiler, CUDA driver headers and access to the host driver. This WSL checkout used the headers already shipped with `tfgpu`. Both modes launch a second executable and exchange control messages over a Unix socket.

```bash
CUDA_HEADERS="$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cuda_runtime/include"
/usr/bin/c++ -std=c++17 -Wall -Wextra -O2 -I"$CUDA_HEADERS" tools/cuda_ipc.cpp -L/usr/lib/wsl/lib -lcuda -o target/cuda_ipc
timeout 30 target/cuda_ipc vmm
timeout 30 target/cuda_ipc legacy
```

VMM passed on this host. The legacy command reproduces an import failure and exits nonzero. The study covers the other candidate tools and their intended uses. [Tool study](docs/tools.md) · [Numerical results and run record](docs/plans/first-port-result.md)
