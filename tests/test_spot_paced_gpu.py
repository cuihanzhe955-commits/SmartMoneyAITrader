import pytest

from scripts import spot_paced_gpu as gpu

BASE = "81, 4, 90, 2048, Not Active, Not Active"
PACED = "83, 3, 85, 2048, Not Active, Not Active"
HOT = "84, 4, 60, 4096, Not Active, Not Active"


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        (BASE, "full"),
        ("1, 120, 0, 4096, Not Active, Not Active", "full"),
        (PACED, "paced"),
        ("81, 3, 85, 2048, Not Active, Not Active", "paced"),
        ("82, 4, 85, 2048, Not Active, Not Active", "paced"),
        (HOT, "wait"),
        ("81, 2, 50, 4096, Not Active, Not Active", "wait"),
        ("82, 4, 86, 4096, Not Active, Not Active", "wait"),
        ("80, 6, 91, 4096, Not Active, Not Active", "wait"),
        ("80, 6, 50, 2047, Not Active, Not Active", "wait"),
        ("80, 6, 50, 4096, Active, Not Active", "wait"),
        ("80, 6, 50, 4096, Not Active, Active", "wait"),
        ("80, 6, 50, 4096, Not Active, N/A", "wait"),
        ("81, 121, 50, 4096, Not Active, Not Active", "wait"),
        ("0, 6, 50, 4096, Not Active, Not Active", "wait"),
        ("81, 6, -1, 4096, Not Active, Not Active", "wait"),
        ("81, 6, 50, 4096, Not Active", "wait"),
        ("81, 6, 50, 4096, Not Active, Not Active, 1", "wait"),
        ("81.5, 6, 50, 4096, Not Active, Not Active", "wait"),
        (f"{BASE}\n{BASE}", "wait"),
        ("", "wait"),
    ],
)
def test_telemetry_decision(sample, expected):
    assert gpu.decide(sample) == expected


class FakeClock:
    def __init__(self):
        self.elapsed = 0.0
        self.delays = []

    def now(self):
        return self.elapsed

    def sleep(self, seconds):
        assert seconds > 0
        self.delays.append(seconds)
        self.elapsed += seconds


def test_each_poll_reads_fresh_telemetry_and_paces_warm_gpu():
    clock = FakeClock()
    samples = iter([BASE, PACED])
    reads = []

    def read():
        sample = next(samples)
        reads.append(sample)
        return sample

    pacer = gpu.Pacer(read, now=clock.now, sleep=clock.sleep)
    assert pacer.poll(force=True) is None
    assert reads == [BASE]
    before = clock.elapsed
    assert pacer.poll() is None
    assert reads == [BASE, PACED]
    assert clock.elapsed > before


def test_unavailable_and_hot_samples_rechecked_before_admission():
    clock = FakeClock()
    samples = iter(["", HOT, BASE])
    reads = []

    def read():
        sample = next(samples)
        reads.append(sample)
        return sample

    pacer = gpu.Pacer(read, now=clock.now, sleep=clock.sleep, budget=15)
    assert pacer.poll() is None
    assert reads == ["", HOT, BASE]
    assert len(clock.delays) == 2
    assert all(0 < seconds <= 5 for seconds in clock.delays)


@pytest.mark.parametrize("sample", ["", HOT])
def test_pacer_stops_when_wait_budget_is_exhausted(sample):
    clock = FakeClock()
    reads = []

    def read():
        # Keep a regression from spinning forever if the wait budget is ignored.
        assert len(reads) < 20
        reads.append(clock.elapsed)
        return sample

    pacer = gpu.Pacer(read, now=clock.now, sleep=clock.sleep, budget=7)
    with pytest.raises(RuntimeError):
        pacer.poll()
    assert reads
    assert 0 < clock.elapsed <= 7
    assert all(0 < seconds <= 5 for seconds in clock.delays)
