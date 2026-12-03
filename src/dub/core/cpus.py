"""The CPUs this container may really use, and the thread counts that follow from it.

M19 (2026-12-03): a pod saw the host's 100 cores while its cgroup quota was 21.25 CPUs.
numpy, torch, OpenMP and CTranslate2 sized their thread pools for 100 cores in every worker
process, and the job ran up to 256 CPU steps (ffmpeg, numpy) at once: the kernel throttled
the container in 8.5% of its scheduling periods (98 CPU-minutes held back over two runs), the
CPU steps ran 2-7x slower than on another pod, and the workers that feed the GPU starved with
them (the GPU 44% busy while voicing). The same lesson as Go's automaxprocs or the JVM's
container support: size from the quota, not from the cores in sight.
"""

from __future__ import annotations

import os
from pathlib import Path

CGROUP = Path("/sys/fs/cgroup")


def effective_cpus(cgroup: Path = CGROUP) -> float:
    """CPUs this process may use: the cgroup v2 (cpu.max) or v1 (cfs quota) limit when one is
    set, else the CPUs it may be scheduled on."""
    try:
        quota, period = (cgroup / "cpu.max").read_text().split()[:2]
        if quota != "max" and int(period) > 0:
            return int(quota) / int(period)
    except (OSError, ValueError):
        pass
    try:
        quota_us = int((cgroup / "cpu" / "cpu.cfs_quota_us").read_text())
        period_us = int((cgroup / "cpu" / "cpu.cfs_period_us").read_text())
        if quota_us > 0 and period_us > 0:
            return quota_us / period_us
    except (OSError, ValueError):
        pass
    try:
        return float(len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return float(os.cpu_count() or 1)


def cpu_step_slots(cpus: float, workers: int = 6) -> int:
    """CPU steps a job runs at once: the quota less a core for each model worker (they feed
    the GPU), at least 2."""
    return max(2, int(cpus) - workers)


def worker_threads(cpus: float, workers: int = 6) -> int:
    """Intra-op threads (OpenMP, BLAS, torch) for one model worker: a share of the quota,
    1 to 4 (their work is on the GPU; the CPU side is feature extraction and glue)."""
    return max(1, min(4, int(cpus) // max(1, workers)))


THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS")  # fmt: skip
