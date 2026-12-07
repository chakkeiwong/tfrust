# First Rust port of a BayesFilter likelihood and a TFP HMC transition

## Question and comparator

Can a native worker evaluate one real BayesFilter likelihood and use its gradient in one calibrated HMC transition? Compare float64 results with the installed TFP `HamiltonianMonteCarlo.one_step` and the sibling BayesFilter `tf_kalman_filter` and `tf_masked_kalman_filter`. Python supplies the oracle during development. The executable must also answer requests when launched with just its system libraries.

## Scope and assumptions

| Choice and provenance | Reason, risk and early check | Status |
|---|---|---|
| One latent state, one observation per date, constant coefficients | Smallest local Kalman case with a likelihood and an estimable parameter. Include nonzero offsets, nonunit loadings, a nonstationary initial distribution and missing dates to expose timing or convention errors. | POC scope |
| Infer the transition and observation offsets with independent standard normal priors | Both offsets affect later innovations. Replay the derivative of the entire likelihood against TensorFlow autodiff. The prior is a fixture choice. | Test target |
| Unit mass, fixed step size and leapfrog count, as in a basic TFP HMC step | Replay the actual initial momentum and acceptance variate from TFP. Exercise an acceptance and a rejection, including a move with appreciable energy error. | Reference configuration |
| CPU float64, absolute and relative tolerances both 1e-10 | Small well-conditioned finite examples. Compare shapes first and require every component to be finite. Check filtered paths, total log likelihood, score, proposed position and momentum, raw log acceptance ratio, decision and returned state. | Engineering tolerance |
| Multiple requests through a persistent pipe, DLPack in one process and Depyler on two small inputs | These exercise different mechanisms. Check decoded replies, storage sharing and lifetime, and generated Rust compilation and values, respectively. | Tool probes |

## Skeptical audit and decisions

A second handwritten Python filter could duplicate the same timing error as the port. Use the actual BayesFilter package. Different random streams could make two correct proposals disagree. Record TFP's random inputs and compare one transition at a time. File or pipe round trips only check the control protocol. They supply no evidence about CUDA IPC, tail latency or deployment on another OS. Study GPU sharing separately. A generated file is insufficient evidence of a working port. Compile it and run the same numerical examples.

The pass criterion is agreement on all declared deterministic quantities and both branches, across the process boundary. Wrong reference checkout, missing comparators, nonfinite output on a valid fixture, mismatched shapes or a failed comparison veto acceptance. An invalid harness triggers repair and a rerun. A failed transpilation only rules out that input and tool version. Build time, code size and elapsed time are descriptive. There is no sampler ranking, convergence test, performance threshold or backend default decision here.

The final pages of the share explicitly allow private TensorFlow C libraries. The standalone scalar port tests one allowed deployment option. Study the private-runtime path alongside it. For CUDA IPC, test a dedicated allocation between two fresh processes on the actual driver independently of the numerical comparison. A round trip of known values passes the transport smoke check. An explicit driver capability error records the limit of that path on this host. Neither outcome estimates latency. For DLPack, check same-process sharing separately.

For the private-runtime smoke check, trace BayesFilter's dense likelihood with a dynamic time dimension and run the resulting GraphDef through the native TensorFlow C API at two sequence lengths. Compare the scalar values against the Python reference at the same tolerances. Reject missing operations, a Python callback, a failed load or a numerical mismatch. Use the installed C ABI from the same build as the exporter. This tests the graph and ABI together. Target-host packaging, compatibility with a different TF build and GPU placement require separate evidence.

For the cross-framework GPU DLPack check, use the cached PyTorch CUDA build in an isolated module directory. Require a TensorFlow GPU tensor, matching device addresses through two independent DLPack exports, and the expected GPU calculation on return from PyTorch. Synchronize Torch before exporting the result back to TF's legacy capsule API. Record native loading failures independently of numerical agreement.

## Run and record

From the repository root with the Rust tools on PATH, run `cargo test --locked`, `cargo build --release --locked`, and `python tools/check_reference.py` with the tfgpu interpreter. The oracle deliberately hides GPU devices and uses traced kernels with stable signatures. Run `python tools/check_dlpack.py` and `python tools/check_depyler.py` as separate probes. Retain the reference cases under `fixtures/` and the result, environment, commands and limits in `docs/plans/first-port-result.md`. Subsequent replays of the saved cases require only the worker and Python's standard library.
