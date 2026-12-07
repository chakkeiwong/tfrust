"""Send an array to a local Dask-CUDA worker over UCXX and verify its sum."""

from tempfile import TemporaryDirectory

import numpy as np
from dask_cuda import LocalCUDACluster
from distributed import Client


def main():
    with TemporaryDirectory() as spill, LocalCUDACluster(
        protocol="ucxx", host="127.0.0.1", n_workers=1, threads_per_worker=1,
        local_directory=spill, dashboard_address=None,
    ) as cluster, Client(cluster) as client:
        client.wait_for_workers(1, timeout=20)
        values = np.arange(256, dtype=np.int64)
        data = client.scatter(values)
        total = client.submit(np.sum, data).result(timeout=20)
        assert total == 32640
        print(f"{cluster.scheduler_address} round trip passed, host array sum {total}")


if __name__ == "__main__":
    main()
