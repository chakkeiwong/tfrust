"""Compare the Rust worker with the installed TFP and sibling BayesFilter implementations."""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

from replay import FIXTURE, ROOT, WORKER, replay


MODEL_FIELDS = ("initial_mean", "initial_variance", "transition", "process_variance",
                "loading", "observation_variance", "jitter")


def kalman_args(tf, offsets, model, observations):
    initial_mean, initial_variance, a, q, h, r, jitter = tf.unstack(model)
    return dict(
        observations=observations,
        transition_offset=offsets[0:1], transition_matrix=tf.reshape(a, [1, 1]),
        transition_covariance=tf.reshape(q, [1, 1]), observation_offset=offsets[1:2],
        observation_matrix=tf.reshape(h, [1, 1]), observation_covariance=tf.reshape(r, [1, 1]),
        initial_state_mean=tf.reshape(initial_mean, [1]),
        initial_state_covariance=tf.reshape(initial_variance, [1, 1]), jitter=jitter,
    )


def reference_cases(checkout):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    sys.path.insert(0, str(checkout))
    import tensorflow as tf
    import tensorflow_probability as tfp
    from bayesfilter.linear import kalman_tf
    from tensorflow_probability.python.internal import samplers
    from tensorflow_probability.python.mcmc import hmc, metropolis_hastings

    source = Path(kalman_tf.__file__).resolve()
    if source != checkout / "bayesfilter/linear/kalman_tf.py":
        raise RuntimeError(f"wrong BayesFilter checkout: {source}")
    F = tf.float64
    spec = tf.TensorSpec
    inputs = [spec([2], F), spec([7], F), spec([None, 1], F), spec([None, 1], tf.bool)]

    def filter_oracle(masked):
        @tf.function(input_signature=inputs)
        def evaluate(offsets, model, observations, mask):
            with tf.GradientTape() as tape:
                tape.watch(offsets)
                kwargs = kalman_args(tf, offsets, model, observations)
                if masked:
                    value, means, variances = kalman_tf.tf_masked_kalman_filter(
                        **kwargs, observation_mask=mask, return_filtered=True,
                    )
                else:
                    value, means, variances = kalman_tf.tf_kalman_filter(**kwargs, return_filtered=True)
            return dict(log_likelihood=value, gradient=tape.gradient(value, offsets),
                        filtered_mean=means[:, 0], filtered_variance=variances[:, 0, 0])
        return evaluate

    @tf.function(input_signature=[*inputs, spec([], F), spec([], tf.int32), spec([2], tf.int32)])
    def hmc_oracle(state, model, observations, mask, step_size, steps, seed):
        def target(offsets):
            ll = kalman_tf.tf_masked_kalman_log_likelihood(
                **kalman_args(tf, offsets, model, observations), observation_mask=mask,
            )
            return ll - 0.5 * tf.reduce_sum(tf.square(offsets))

        kernel = tfp.mcmc.HamiltonianMonteCarlo(target, step_size, steps)
        next_state, result = kernel.one_step(state, kernel.bootstrap_results(state), seed=seed)
        prop = result.proposed_results
        # metropolis_hastings.one_step draws from the second split of its recorded seed.
        _, acceptance_seed = samplers.split_seed(result.seed)
        uniform = samplers.uniform([], dtype=F, seed=acceptance_seed)
        return dict(proposal=result.proposed_state, final_momentum=prop.final_momentum[0],
                    proposal_log_prob=prop.target_log_prob, proposal_gradient=prop.grads_target_log_prob[0],
                    log_accept_ratio=result.log_accept_ratio, accepted=result.is_accepted, state=next_state,
                    draws=dict(momentum=prop.initial_momentum[0], uniform=uniform))

    model = dict(initial_mean=0.35, initial_variance=0.45, transition=-0.65, process_variance=0.09,
                 loading=1.3, observation_variance=0.22, jitter=0.015)
    offsets = [0.12, -0.18]
    dense = [0.4, -0.8, 0.1, 0.7, -0.25]
    missing = [None, -0.8, None, 0.7, -0.25]
    dense_filter, masked_filter = filter_oracle(False), filter_oracle(True)

    def tensors(m, obs):
        row = tf.constant([[0.0 if y is None else y] for y in obs], F)
        mask = tf.constant([[y is not None] for y in obs], tf.bool)
        return tf.constant(offsets, F), tf.constant([m[k] for k in MODEL_FIELDS], F), row, mask

    def native_values(values):
        return tf.nest.map_structure(lambda x: x.numpy().tolist(), values)

    cases = []
    for name, m, obs in [
        ("dense", model, dense), ("gaps", model, missing), ("all_missing", model, [None] * 3),
        ("noiseless_observation", dict(model, process_variance=0.0, observation_variance=0.0,
                                     jitter=0.0, loading=-1.7), [0.3]),
    ]:
        oracle = masked_filter if None in obs else dense_filter
        result = oracle(*tensors(m, obs))
        cases.append(dict(name=name, request=dict(v=1, op="kalman", offsets=offsets, model=m, observations=obs),
                          expected=native_values(result)))

    seed = [29, 71]
    for name, eps, count in [("hmc_small_step", 0.12, 4), ("hmc_rejection", 0.55, 3),
                             ("hmc_large_step", 0.95, 3)]:
        result = native_values(hmc_oracle(*tensors(model, missing), tf.constant(eps, F),
                                          tf.constant(count), tf.constant(seed)))
        cases.append(dict(name=name, request=dict(v=1, op="hmc", model=model, observations=missing,
                          state=offsets, draws=result["draws"], step_size=eps, steps=count), expected=result))
    assert {case["expected"]["accepted"] for case in cases if case["request"]["op"] == "hmc"} == {True, False}
    revision = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"],
                              text=True, capture_output=True)
    sources = [source, Path(inspect.getfile(hmc)), Path(inspect.getfile(metropolis_hastings))]
    metadata = dict(tensorflow=tf.__version__, tfp=tfp.__version__, bayesfilter_commit=revision.stdout.strip() or None,
                    file_sha256={s.name: hashlib.sha256(s.read_bytes()).hexdigest() for s in sources},
                    device="CPU (GPU intentionally hidden)", seed=seed, dtype="float64")
    return dict(source=metadata, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, default=WORKER)
    parser.add_argument("--bayesfilter-root", type=Path, default=ROOT.parent / "BayesFilter")
    parser.add_argument("--write-fixtures", action="store_true", help="replace the snapshot after a successful comparison")
    args = parser.parse_args()
    reference = reference_cases(args.bayesfilter_root.resolve())
    replay(args.worker, reference["cases"])
    if args.write_fixtures:
        temp = FIXTURE.with_suffix(".tmp")
        temp.write_text(json.dumps(reference, indent=2, allow_nan=False) + "\n")
        temp.replace(FIXTURE)
