"""Learns how long Search and QnA requests take, so the wait bar matches reality."""
import json
import os
import statistics
import threading
import time
from collections import deque

MIN_SAMPLES = 5
WINDOW = 50


class WaitEstimator:
    """Wait Estimate for one feature: the median of its last WINDOW Timing Samples.

    Every sample is appended to a JSONL log (kept in full for later analysis);
    on startup only the log's tail is loaded.
    """

    def __init__(self, log_path, default_ms):
        self.log_path = os.fspath(log_path)
        self.default_ms = default_ms
        self._lock = threading.Lock()
        self._samples = deque(self._read_tail(), maxlen=WINDOW)

    def record(self, ms):
        ms = round(ms)
        line = json.dumps({"ts": time.time(), "ms": ms})
        with self._lock:
            self._samples.append(ms)
            os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def estimate_ms(self):
        with self._lock:
            samples = list(self._samples)
        if len(samples) < MIN_SAMPLES:
            return self.default_ms
        return round(statistics.median(samples))

    def _read_tail(self):
        if not os.path.exists(self.log_path):
            return []
        with open(self.log_path, encoding="utf-8") as f:
            tail = deque(f, maxlen=WINDOW)
        samples = []
        for line in tail:
            # A server killed mid-write can leave a truncated last line.
            try:
                samples.append(json.loads(line)["ms"])
            except (ValueError, KeyError, TypeError):
                continue
        return samples
