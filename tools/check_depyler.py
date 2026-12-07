"""Try both Depyler examples, compile the emitted Rust, and run independent test inputs."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
DRIVERS = {
    "scalar": """
fn main() {
    assert_eq!(predict_mean(-0.5, 2.0, 0.25), -0.75);
    assert_eq!(predict_mean(0.0, -3.0, 1.5), 1.5);
}
""",
    # A successful replacement must implement an actual matrix-vector product.
    "tensor": """
fn main() {
    let matrix = vec![vec![0.5_f64, 0.2], vec![-0.25, 1.0]];
    let mean = vec![2.0_f64, -1.0];
    let offset = vec![0.1_f64, 0.5];
    let y = predict_mean(matrix, mean, offset);
    assert!((y[0] - 0.9).abs() < 1e-12 && (y[1] + 1.0).abs() < 1e-12);
}
""",
}


def try_example(name, cwd):
    source = cwd / f"depyler_{name}.py"
    shutil.copyfile(EXAMPLES / source.name, source)
    rs = source.with_suffix(".rs")
    commands = [
        ("transpile", ["depyler", "transpile", str(source), "-o", str(rs)]),
        ("compile", ["rustc", "--edition=2021", "probe.rs", "--extern", "emitted=libemitted.rlib", "-o", "probe"]),
        ("execute", [str(cwd / "probe")]),
    ]
    for stage, command in commands:
        if stage == "compile":
            # Compile the emitted module untouched first to distinguish an invalid
            # module from an incompatible caller signature.
            standalone = subprocess.run(["rustc", "--edition=2021", "--crate-type=rlib",
                                         "--crate-name=emitted", str(rs), "-o", "libemitted.rlib"],
                                        cwd=cwd, capture_output=True, text=True, timeout=45)
            if standalone.returncode:
                print(f"{name}: emitted module failed to compile\n{standalone.stderr[:1400]}")
                return False
            (cwd / "probe.rs").write_text("use emitted::predict_mean;\n" + DRIVERS[name])
        result = subprocess.run(command, cwd=cwd, text=True, capture_output=True, timeout=45)
        if result.returncode:
            print(f"{name}: {stage} failed\n{(result.stderr or result.stdout)[:1400]}")
            return False
    print(f"{name}: emitted Rust compiled and ran the numerical examples")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", type=Path, help="retain generated files in a new directory")
    args = parser.parse_args()
    if not shutil.which("depyler") or not shutil.which("rustc"):
        sys.exit("put depyler and rustc on PATH")
    print(subprocess.check_output(["depyler", "--version"], text=True).strip())
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if args.keep:
            work = args.keep.resolve()
            work.mkdir(parents=True, exist_ok=False)
        outcomes = {}
        for item in DRIVERS:
            cwd = work / item
            cwd.mkdir()
            outcomes[item] = try_example(item, cwd)
        if not outcomes["scalar"]:
            sys.exit("typed scalar baseline failed")
