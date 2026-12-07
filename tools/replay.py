"""Send saved reference cases to one native worker using only the Python standard library."""

import argparse
import json
import math
from pathlib import Path
import select
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "fixtures/first-port.json"
WORKER = ROOT / "target/release/tfrust"


def compare(actual, expected, field):
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), field
        return max((compare(actual[k], v, f"{field}.{k}") for k, v in expected.items()), default=0)
    if isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), field
        return max((compare(a, e, f"{field}[{i}]") for i, (a, e) in enumerate(zip(actual, expected))), default=0)
    if isinstance(expected, bool):
        assert actual is expected, (field, actual, expected)
        return 0
    assert type(actual) in (float, int) and math.isfinite(actual) and math.isfinite(expected), field
    assert math.isclose(actual, expected, abs_tol=1e-10, rel_tol=1e-10), (field, actual, expected)
    return abs(actual - expected)


def replay(worker, cases):
    with tempfile.TemporaryDirectory() as cwd, subprocess.Popen(
        [str(worker.resolve())], text=True, cwd=cwd, env={}, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as proc:
        def exchange(frame):
            proc.stdin.write(frame + "\n")
            proc.stdin.flush()
            if not select.select([proc.stdout], [], [], 30)[0]:
                proc.kill()
                raise TimeoutError("worker did not flush its reply")
            reply = json.loads(proc.stdout.readline())
            assert reply.get("v") == 1, reply
            return reply

        for case in cases:
            reply = exchange(json.dumps(case["request"], allow_nan=False))
            assert "ok" in reply, (case["name"], reply)
            delta = compare(reply["ok"], case["expected"], case["name"])
            print(f'{case["name"]:24s}  max absolute difference {delta:.3g}')
        assert exchange("{broken").get("error"), "worker accepted malformed JSON"
        request = next(dict(c["request"]) for c in cases if c["request"]["op"] == "hmc")
        del request["draws"]
        sampled = exchange(json.dumps(request))["ok"]
        request["draws"] = sampled["draws"]
        assert exchange(json.dumps(request))["ok"] == sampled, "native draw replay disagrees"
        proc.stdin.close()
        try:
            assert proc.wait(timeout=10) == 0, "worker failed to exit cleanly"
        except subprocess.TimeoutExpired:
            proc.kill()
            raise
        print("persistent worker recovered from malformed input and replayed its own random draws")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, default=WORKER)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    args = parser.parse_args()
    replay(args.worker, json.loads(args.fixture.read_text())["cases"])
