"""Check one-process DLPack sharing, single consumption and producer lifetime."""

import argparse
import gc
import os
from pathlib import Path
import sys


class CpuCapsule:
    """Adapt TF's legacy capsule API to the NumPy array protocol."""

    def __init__(self, capsule):
        self.capsule = capsule

    def __dlpack__(self, stream=None):
        assert stream is None
        return self.capsule

    def __dlpack_device__(self):
        return (1, 0)  # kDLCPU


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="run the TensorFlow GPU capsule round trip")
    parser.add_argument("--torch", action="store_true", help="also consume the TF tensor from PyTorch")
    parser.add_argument("--torch-site", type=Path, help="optional compatible PyTorch site-packages")
    args = parser.parse_args()
    if not args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import numpy as np
    import tensorflow as tf

    torch = None
    if args.torch or args.torch_site:
        if args.torch_site:
            sys.path.append(str(args.torch_site.resolve()))
        import torch

    if args.gpu:
        devices = tf.config.list_physical_devices("GPU")
        if not devices:
            raise RuntimeError("the GPU probe requires a visible GPU")
        for device in devices:
            tf.config.experimental.set_memory_growth(device, True)
        tf.config.set_soft_device_placement(False)
        with tf.device("/GPU:0"):
            source = tf.constant([1.25, -2.5, 3.75], tf.float64)
            capsule = tf.experimental.dlpack.to_dlpack(source)
            if torch is None:
                tensor = tf.experimental.dlpack.from_dlpack(capsule)
                del source
                squared = tf.square(tensor)
            else:
                view = torch.utils.dlpack.from_dlpack(capsule)
                other = torch.utils.dlpack.from_dlpack(tf.experimental.dlpack.to_dlpack(source))
                assert view.is_cuda and view.dtype == torch.float64 and view.data_ptr() == other.data_ptr()
                del source, other
                output = torch.square(view)
                # TF consumes a raw capsule here and cannot negotiate Torch's producing stream.
                torch.cuda.current_stream(view.device).synchronize()
                squared = tf.experimental.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(output))
                del view, output
                print(f"PyTorch {torch.__version__} shared the GPU allocation and squared its values")
            assert "GPU:0" in squared.device and tf.reduce_sum(squared).numpy() == 21.875
        print(f"TF {tf.__version__} GPU DLPack round trip passed on {squared.device}")
        return

    original = tf.constant([[0.25, -0.75], [0.0, 2.0]], tf.float64)
    capsule = tf.experimental.dlpack.to_dlpack(original)
    first = np.from_dlpack(CpuCapsule(capsule))
    try:
        tf.experimental.dlpack.from_dlpack(capsule)
    except (ValueError, tf.errors.InvalidArgumentError):
        pass
    else:
        raise AssertionError("a consumed capsule was accepted twice")
    second = np.from_dlpack(CpuCapsule(tf.experimental.dlpack.to_dlpack(original)))
    assert np.shares_memory(first, second)
    assert first.shape == (2, 2) and first.dtype == np.float64
    if torch is not None:
        t = torch.utils.dlpack.from_dlpack(tf.experimental.dlpack.to_dlpack(original))
        assert t.data_ptr() == first.ctypes.data and t.dtype == torch.float64
        returned = tf.experimental.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(t))
        view = np.from_dlpack(CpuCapsule(tf.experimental.dlpack.to_dlpack(returned)))
        assert np.shares_memory(first, view)
        del t, returned, view
        print(f"PyTorch {torch.__version__} shared the same address on a TF → Torch → TF round trip")
    del original, capsule, second
    gc.collect()
    np.testing.assert_array_equal(first, [[0.25, -0.75], [0.0, 2.0]])
    print(f"TF {tf.__version__} → NumPy {np.__version__} shared storage, single consumption and lifetime passed (CPU)")


if __name__ == "__main__":
    main()
