import json

from app.wait_estimate import WaitEstimator


def test_wait_estimate_is_the_default_before_enough_timing_samples(tmp_path):
    estimator = WaitEstimator(tmp_path / "search.jsonl", default_ms=3000)
    for ms in (100, 200, 300, 400):
        estimator.record(ms)

    assert estimator.estimate_ms() == 3000


def test_wait_estimate_is_the_median_so_one_slow_request_does_not_skew_it(tmp_path):
    estimator = WaitEstimator(tmp_path / "qa.jsonl", default_ms=25000)
    for ms in (8000, 9000, 10000, 11000, 90000):
        estimator.record(ms)

    assert estimator.estimate_ms() == 10000


def test_wait_estimate_only_considers_the_last_50_timing_samples(tmp_path):
    estimator = WaitEstimator(tmp_path / "search.jsonl", default_ms=3000)
    for _ in range(50):
        estimator.record(9000)
    for _ in range(50):
        estimator.record(1000)

    assert estimator.estimate_ms() == 1000


def test_timing_samples_survive_a_server_restart(tmp_path):
    log_path = tmp_path / "timings" / "qa.jsonl"
    before_restart = WaitEstimator(log_path, default_ms=25000)
    for ms in (12000, 13000, 14000, 15000, 16000):
        before_restart.record(ms)

    after_restart = WaitEstimator(log_path, default_ms=25000)

    assert after_restart.estimate_ms() == 14000


def test_each_timing_sample_is_logged_as_a_json_line_with_its_time(tmp_path):
    log_path = tmp_path / "search.jsonl"
    estimator = WaitEstimator(log_path, default_ms=3000)
    estimator.record(1234)
    estimator.record(2345)

    lines = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert [line["ms"] for line in lines] == [1234, 2345]
    assert all(isinstance(line["ts"], (int, float)) for line in lines)
