"""Start a private Triton server and check one HTTP inference on its CPU identity backend."""

from pathlib import Path
import socket
import subprocess
import tempfile
import time

import numpy as np
import tritonclient.http as http


ROOT = Path(__file__).resolve().parents[1]
CONFIG = """
name: "identity"
backend: "identity"
max_batch_size: 0
input [{ name: "INPUT0" data_type: TYPE_FP32 dims: [3] }]
output [{ name: "OUTPUT0" data_type: TYPE_FP32 dims: [3] }]
instance_group [{kind: KIND_CPU}]
"""


def main():
    with tempfile.TemporaryDirectory() as directory:
        repo = Path(directory)
        (repo / "identity" / "1").mkdir(parents=True)
        (repo / "identity" / "config.pbtxt").write_text(CONFIG)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        command = [
            "bash", str(ROOT / "tools/tritonserver-local.sh"), f"--model-repository={repo}",
            "--http-address=127.0.0.1", f"--http-port={port}", "--allow-grpc=false",
            "--allow-metrics=false", "--exit-timeout-secs=3",
        ]
        with subprocess.Popen(command) as server:
            try:
                with http.InferenceServerClient(f"127.0.0.1:{port}", connection_timeout=1, network_timeout=5) as client:
                    deadline = time.monotonic() + 30
                    while server.poll() is None and time.monotonic() < deadline:
                        try:
                            if client.is_server_ready() and client.is_model_ready("identity"):
                                break
                        except OSError:
                            pass
                        time.sleep(0.15)
                    else:
                        raise RuntimeError(f"Triton did not become ready (exit {server.poll()})")
                    values = np.array([1.25, -2.5, 3.75], dtype=np.float32)
                    tensor = http.InferInput("INPUT0", values.shape, "FP32")
                    tensor.set_data_from_numpy(values)
                    reply = client.infer("identity", [tensor]).as_numpy("OUTPUT0")
                    np.testing.assert_array_equal(reply, values)
                    print("Triton", client.get_server_metadata()["version"], "HTTP inference passed", reply)
            finally:
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        server.kill()


if __name__ == "__main__":
    main()
