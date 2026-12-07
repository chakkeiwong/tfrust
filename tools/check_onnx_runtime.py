"""Smoke-test TensorFlow function conversion and ONNX Runtime execution on CPU."""

import argparse
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import onnx
import onnxruntime as ort
import tensorflow as tf
import tf2onnx


INPUT_SIGNATURE = [tf.TensorSpec([2, 3], tf.float32, name="x")]


@tf.function(input_signature=INPUT_SIGNATURE)
def calculation(x):
    return {"result": tf.linalg.matmul(x, x, transpose_b=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", type=Path, help="write ONNX and SavedModel inputs for the Rust probes")
    args = parser.parse_args()
    model, _ = tf2onnx.convert.from_function(
        calculation,
        input_signature=INPUT_SIGNATURE,
        opset=17,
        output_path=None,
    )
    onnx.checker.check_model(model)
    if args.export_dir:
        args.export_dir.mkdir(parents=True, exist_ok=True)
        onnx.save(model, args.export_dir / "gram.onnx")
        tf.saved_model.save(
            tf.Module(), str(args.export_dir / "saved_model"),
            signatures={"serving_default": calculation.get_concrete_function()},
        )

    input_values = np.array([[1.0, -2.0, 0.5], [0.25, 3.0, -1.0]], dtype=np.float32)
    expected = calculation(tf.convert_to_tensor(input_values))["result"].numpy()
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    actual = session.run(["result"], {"x": input_values})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    print(
        f"TF {tf.__version__} -> tf2onnx {tf2onnx.__version__} -> "
        f"ONNX {onnx.__version__} / ONNX Runtime {ort.__version__} passed"
    )


if __name__ == "__main__":
    main()
