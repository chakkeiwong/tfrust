# First Rust port and transport results

December 6, 2026. The Rust worker reproduced four BayesFilter cases and three TFP HMC transitions. A separate native process executed an exported BayesFilter likelihood through the private TensorFlow C ABI. The only transport failure was importing the legacy CUDA IPC handle. [Plan](first-port.md) · [Tool study](../tools.md)

## Numerical comparison

All values use float64. The harness checks array lengths, every element, both offset derivatives and the exact accept/reject decision. The table gives the largest absolute difference over all returned numerical fields in each request. The criterion was `math.isclose` with both relative and absolute tolerances set to `1e-10`. [Inputs, expected outputs and source hashes](../../fixtures/first-port.json)

| Case | Reference log likelihood or raw HMC log acceptance ratio | Maximum absolute difference | Outcome |
|---|---:|---:|---|
| Dense, five dates | −4.5045314388 | 4.44e-16 | Passed |
| Missing first and middle observations | −3.2773051396 | 8.88e-16 | Passed |
| Three missing dates | 0 | 0 | Predictions advanced, score zero |
| Noiseless observation, positive innovation variance | −0.6999338361 | 1.11e-16 | Passed |
| HMC, 4 steps of 0.12 | −0.0154203346 | 1.78e-15 | Accepted the proposal |
| HMC, 3 steps of 0.55 | −4.2487585712 | 4.44e-15 | Retained the original state |
| HMC, 3 steps of 0.95 | −43611.9367085345 | 7.28e-12 | Retained the original state |

The intermediate step size was added after inspecting the fixture to exercise a rejection with moderate energy error. These steps and the seed select test branches. They have no standing as sampler-tuning choices. The analytic one-step Gaussian test in Rust provides a check independent of the TF implementation.

### Filter and force

Let the transition and observation offsets be $c,d$, and the fixed transition and observation loadings be $a,h$. The prior filtered state has mean $m$ and variance $P$. BayesFilter applies $m^- = c + a m$ and $P^- = a^2P + Q$ before every observation, including the first. For an observed value $y$, the residual is $v=y-d-hm^-$, the innovation variance is $S=h^2P^-+R+j$ with jitter $j$, and the gain is $K=P^-h/S$. The observed row contributes $-\tfrac12[\log(2\pi)+\log S+v^2/S]$. The filter sets $m=m^-+Kv$ and uses the Joseph update $P=(1-Kh)^2P^-+K^2(R+j)$. On a missing date it retains the prediction. These are the scalar forms of the local dense and masked updates. [BayesFilter source](../../../BayesFilter/bayesfilter/linear/kalman_tf.py) · [Rust implementation](../../src/kalman.rs)

Only the offsets vary, so $P^-$, $S$ and $K$ are independent of the two inferred parameters. If $g$ is the derivative of the previous mean with respect to $(c,d)$, prediction gives $g^-=(1,0)+ag$. Differentiating the predicted observation gives $b=(0,1)+hg^-$. Since $\partial v=-b$, the row adds $vb/S$ to the likelihood score. Updating the mean gives $g=g^- -Kb$. A missing row carries $g^-$ forward without a score increment. The oracle differentiates the actual BayesFilter likelihood with TensorFlow's gradient tape. Parameters that change $S$ or $K$ require additional derivative terms.

The HMC target is the log likelihood minus $(c^2+d^2)/2$, up to a constant. The leapfrog force adds the prior gradient $-(c,d)$ to the full likelihood score. With identity mass, each step makes a half momentum update, a position update and a second half momentum update. The raw Metropolis log ratio is the proposed minus current log density plus $(\lVert p_0\rVert^2-\lVert p_L\rVert^2)/2$. Both implementations accept when $\log u$ is below that ratio. The Rust replay uses TFP's returned initial momentum and reconstructs its actual acceptance uniform from the Metropolis kernel's recorded seed. Neither transformed coordinates nor an approximate force enters this calculation. The comparison checks the proposal and final momentum even on rejection. [TFP HMC source](https://github.com/tensorflow/probability/blob/v0.25.0/tensorflow_probability/python/mcmc/hmc.py) · [TFP Metropolis source](https://github.com/tensorflow/probability/blob/v0.25.0/tensorflow_probability/python/mcmc/metropolis_hastings.py) · [Rust transition](../../src/hmc.rs)

## Engineering decisions

| Decision | Primary criterion | Veto or failure | Main uncertainty | Next discriminating use |
|---|---|---|---|---|
| Keep the Rust worker as a reference-backed POC | All seven cases and the independent Rust tests passed | Invalid version, malformed input, negative variance and singular innovation returned errors | Scalar constant-coefficient model, two offset derivatives | Exercise a multivariate likelihood, including parameters that change covariance |
| Keep private TF as an available route | One GraphDef, lengths 1 and 5, native C values −1.1122084054063 and −4.50453143877947, zero observed difference from Python | The first link attempt exposed mismatched Conda and host linker search paths. The probe now selects a matching compiler/linker and the private dependency directories | Tested with the local TF build | Qualify the private native bundle for the target OS if this route is chosen |
| Use Depyler selectively | Typed scalar output compiled and passed two examples | The TF expression failed to compile as an independent Rust module | Two inputs and one tool build | Try another real dependency-light routine with an independent reference |
| Use DLPack as a same-process comparison | CPU TF/Torch/NumPy shared an address. A TF → Torch → TF GPU round trip matched addresses on export and returned the correct value after Torch synchronization. | No failure for the tested CPU or GPU pairs | Explicit host synchronization was used on the return path | Check completion and device transfers on the actual request |
| Keep VMM as the demonstrated GPU IPC option on this host | Two separate executables observed each other's writes after FD transfer | Legacy import failed twice with `CUDA_ERROR_INVALID_HANDLE`, including after delaying importer initialization | Legacy failure cause, framework allocator integration, crash recovery and request latency | For a real cross-worker tensor, trace producer readiness, copies, release and end-to-end request latency |

The Rust release binary also answered a masked-filter request and an HMC rejection inside an empty Linux mount namespace with only the executable, dynamic loader, libc, libm and libgcc_s mounted. The private-TF test used the native libraries already present on the development machine. The deployment check covers this WSL2 host. The CUDA IPC probe used two 32-bit words with synchronized readback. GPU DLPack used a three-element float64 tensor in one process. The filter/HMC comparisons ran on CPU. Performance, chain convergence and repo-wide backend selection remain open.

## Run record and handoff

| Item | Recorded value |
|---|---|
| Source | New `tfrust` directory, no Git HEAD. BayesFilter `bc522f9bae47a45fa8a9778348e0d2257730fd97`. Source file digests in the fixture. |
| Build | Linux x86-64, glibc 2.35, Rust 1.100.1, Cargo 1.100.1. `Cargo.lock` SHA-256 `522cc794145c1cfadcadd9cc1b44a47da81e20d55c066276ac19cebecff6d3a1`. |
| Reference | `tfgpu`, Python 3.11.15, TF 2.20.0-dev0+selfbuilt, TFP 0.25.0, NumPy 2.1.3. Fixed synthetic observations. TFP stateless seed `[29,71]`. Native random smoke replays its returned draws. |
| Devices | CPU comparisons deliberately set `CUDA_VISIBLE_DEVICES=-1`. Trusted GPU runs used a GeForce RTX 5070 Ti Laptop GPU, driver 621.14, WSL2. Both driver and TensorFlow visibility confirmed. PyTorch 2.12.1+cpu handled the CPU probe. PyTorch 2.11.0+cu128 handled the GPU probe. |
| Wall time | Clean release compilation 7.56 s, final live numerical comparison 9.79 s, Depyler probe 2.32 s. These include setup for the respective commands. |
| Outputs | `target/release/tfrust`, `target/cuda_ipc`, `fixtures/first-port.json` (SHA-256 `13bebab2303331bd992e5f3336a04cf8d07135cc48e0fad2e9a3ecfad96e0332`), this result and the plan. The graph and private C runner can be regenerated with `--keep`. |

From the repository root the recorded Rust builds used `.tools/bin:/usr/bin:/bin` on PATH and `.tools/cargo-home` for Cargo's cache. The development toolchain is outside the worker's runtime dependencies.

```bash
cargo test --offline --locked
cargo build --offline --release --locked
python3 tools/check_reference.py --write-fixtures
TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 python3 tools/check_reference.py
/usr/bin/python3 tools/replay.py
python3 tools/check_depyler.py
python3 tools/check_dlpack.py --torch-site "$HOME/miniconda3/envs/mathdevmcp-backends/lib/python3.11/site-packages"
python3 tools/check_dlpack.py --gpu
python3 tools/check_dlpack.py --gpu --torch-site /tmp/tfrust-torch-cu128-site
python3 tools/check_tf_runtime.py --keep /tmp/tfrust-tf-graph-v3
timeout 30 target/cuda_ipc vmm
timeout 30 target/cuda_ipc legacy
```

The scratch CUDA PyTorch directory used the official CPython 3.11 cu128 wheel (SHA-256 `c9a7ca4c74fae10a58e6175b4b2cea953f9322bb6562bbf339ad6a05f52190ad`), cuSPARSELt 0.7.1, NVSHMEM 3.4.5 and cuFile 1.13.1.3. It reused the installed CUDA 12.9 and cuDNN 9 libraries. This records a pair that loaded and ran the check. It does not establish general compatibility across versions.

The reproducible starting point for the next port is the saved fixture and the persistent IPC client. A plausible reason for the close numerical agreement is that offset-only inference leaves the covariance recursion independent of the parameters. A target with a covariance-dependent score would directly test the part of the mathematics omitted by this specialization. The largest deployment gap is the full GPU-resident TF-to-Torch request under load. [Build and probe instructions](../../README.md)
