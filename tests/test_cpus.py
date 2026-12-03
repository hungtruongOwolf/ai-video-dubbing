"""M19: thread pools and CPU steps sized from the container's CPU quota (dub.core.cpus)."""

from dub.core import cpus


def test_the_cgroup_quota_wins_over_the_cores_in_sight(tmp_path):
    (tmp_path / "cpu.max").write_text("2125000 100000\n")  # the pod of 2026-12-03
    assert cpus.effective_cpus(tmp_path) == 21.25
    v1 = tmp_path / "v1"
    (v1 / "cpu").mkdir(parents=True)
    (v1 / "cpu" / "cpu.cfs_quota_us").write_text("800000\n")
    (v1 / "cpu" / "cpu.cfs_period_us").write_text("100000\n")
    assert cpus.effective_cpus(v1) == 8.0
    # no limit: the CPUs this process may run on
    (tmp_path / "unlimited").mkdir()
    (tmp_path / "unlimited" / "cpu.max").write_text("max 100000\n")
    assert cpus.effective_cpus(tmp_path / "unlimited") >= 1


def test_slots_and_threads_follow_the_quota():
    assert cpus.cpu_step_slots(21.25) == 15  # a core kept for each of 6 model workers
    assert cpus.cpu_step_slots(4) == 2
    assert cpus.worker_threads(21.25) == 3
    assert cpus.worker_threads(100) == 4 and cpus.worker_threads(2) == 1
