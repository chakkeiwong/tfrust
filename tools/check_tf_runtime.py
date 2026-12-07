"""Export a BayesFilter likelihood and run it in a child linked to the private TensorFlow C ABI."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from check_reference import MODEL_FIELDS, kalman_args
from replay import FIXTURE, ROOT, compare


def check_runtime(checkout, work, cc):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    sys.path.insert(0, str(checkout))
    import tensorflow as tf
    from bayesfilter.linear import kalman_tf

    if Path(kalman_tf.__file__).resolve() != checkout / "bayesfilter/linear/kalman_tf.py":
        raise RuntimeError("wrong BayesFilter checkout")
    dense = next(c for c in json.loads(FIXTURE.read_text())["cases"] if c["name"] == "dense")
    model = dense["request"]["model"]

    @tf.function(input_signature=[tf.TensorSpec([None, 1], tf.float64, name="observations")])
    def likelihood(rows):
        # Construct constants inside the trace so only the observations become a graph feed.
        offsets = tf.constant(dense["request"]["offsets"], tf.float64)
        coefficients = tf.constant([model[k] for k in MODEL_FIELDS], tf.float64)
        return kalman_tf.tf_kalman_log_likelihood(**kalman_args(tf, offsets, coefficients, rows))

    concrete = likelihood.get_concrete_function()
    graph = concrete.graph.as_graph_def()
    nodes = list(graph.node) + [n for f in graph.library.function for n in f.node_def]
    assert len(concrete.inputs) == len(concrete.outputs) == 1
    assert not any(n.op in {"PyFunc", "PyFuncStateless", "EagerPyFunc"} for n in nodes)
    graph_file = work / "kalman.pb"
    graph_file.write_bytes(graph.SerializeToString())

    private_lib = Path(tf.sysconfig.get_lib())
    library = next((p for p in [private_lib / "libtensorflow.so.2", private_lib / "libtensorflow_cc.so.2"]
                    if p.is_file()), None)
    if library is None:
        raise RuntimeError(f"no TensorFlow C ABI provider under {private_lib}")
    runner = work / "tf_graph_runner"
    native_dirs = os.pathsep.join([str(private_lib), str(Path(sys.prefix) / "lib")])
    compiler = shutil.which(cc)
    if compiler is None:
        raise RuntimeError(f"C compiler unavailable: {cc}")
    build_env = dict(os.environ, PATH=str(Path(compiler).parent) + os.pathsep + os.environ["PATH"])
    subprocess.run([compiler, "-std=c11", "-O2",
                    str(ROOT / "tools/tf_graph_runner.c"), "-I", tf.sysconfig.get_include(),
                    str(library), "-Wl,-rpath-link," + native_dirs,
                    "-Wl,-rpath," + str(private_lib), "-o", str(runner)], env=build_env, check=True)
    child_env = dict(CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="3")
    # The Conda build can require private C++/OpenMP libraries alongside TF.
    child_env["LD_LIBRARY_PATH"] = native_dirs
    rows = dense["request"]["observations"]
    for series in [rows[:1], rows]:
        expected = likelihood(tf.constant([[v] for v in series], tf.float64)).numpy().item()
        result = subprocess.check_output([str(runner), str(graph_file), concrete.inputs[0].op.name,
                                          concrete.outputs[0].op.name, *map(str, series)], env=child_env,
                                         text=True, timeout=30)
        actual = float(result)
        delta = compare(actual, expected, "private C ABI")
        if len(series) == len(rows):
            compare(actual, dense["expected"]["log_likelihood"], "saved dense reference")
        print(f"T={len(series)}  native likelihood {actual:.15g}  absolute difference {delta:.3g}")
    print(f"CPU (GPU intentionally hidden), C ABI provider {library.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bayesfilter-root", type=Path, default=ROOT.parent / "BayesFilter")
    parser.add_argument("--cc", default=shutil.which("cc", path=os.defpath) or "cc",
                        help="host C compiler and matching linker")
    parser.add_argument("--keep", type=Path, help="retain the graph and native executable in a new directory")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if args.keep:
            work = args.keep.resolve()
            work.mkdir(parents=True, exist_ok=False)
        check_runtime(args.bayesfilter_root.resolve(), work, args.cc)
