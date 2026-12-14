"""Learn bounded input reservation factors from local, metered run records."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from statistics import median

ESTIMATOR = "chars-v1"
_MIN_SAMPLES = 3
_MIN_RUNS = 2
_NEARBY_SIZE_TOLERANCE = 0.15
_LONG_SCRIPT_TASKS = {"script_outline", "script_segment"}


@dataclass(frozen=True)
class InputEstimate:
    baseline: int
    factor: float = 1.0
    samples: int = 0
    basis: str = "conservative_default"

    @property
    def tokens(self) -> int:
        return ceil(self.baseline * self.factor)


def _band(tokens: int) -> str:
    if tokens < 3000:
        return "small"
    if tokens < 10000:
        return "medium"
    return "large"


def _pairs(record):
    execution = record.get("execution") or {}
    if not isinstance(execution, dict) or execution.get("llm_mode") != "real":
        return
    calls = execution.get("calls")
    if not isinstance(calls, list):
        return
    # Untagged audit files include an older UTF-8 byte formula. Its run-wide
    # median was below 0.35 in the archived comparison. Ambiguous files stay out.
    legacy_ratios = [
        call["input_tokens"] / call["input_token_estimate"]
        for call in calls
        if isinstance(call, dict)
        and call.get("estimator_version") is None
        and call.get("mode") == "real"
        and type(call.get("input_token_estimate")) is int
        and call["input_token_estimate"] > 0
        and type(call.get("input_tokens")) is int
        and call["input_tokens"] > 0
    ]
    use_legacy = len(legacy_ratios) >= 3 and 0.35 <= median(legacy_ratios) <= 1.25
    for call in calls:
        if not isinstance(call, dict) or call.get("mode") != "real":
            continue
        model = call.get("model")
        role = call.get("calibration_task") or call.get("task")
        index = call.get("call")
        if not isinstance(model, str) or not model or not isinstance(role, str):
            continue
        if model != execution.get("requested_model") or type(index) is not int or index < 1:
            continue
        version = call.get("estimator_version")
        if version == ESTIMATOR:
            baseline = call.get("base_input_token_estimate")
        elif version is None and use_legacy:
            baseline = call.get("input_token_estimate")
        else:
            continue
        actual = call.get("input_tokens")
        if type(baseline) is int and baseline > 0 and type(actual) is int and actual > 0:
            ratio = actual / baseline
            if 0.3 <= ratio <= 2:
                yield (model, role), index, baseline, ratio


class TokenCalibration:
    def __init__(self, directory: Path | None = None):
        self.samples = defaultdict(lambda: defaultdict(list))
        if directory is None:
            return

        candidates = []
        for path in directory.glob("*.json"):
            try:
                stat = path.stat()
                if path.is_file() and stat.st_size <= 2_000_000:
                    candidates.append((stat.st_mtime_ns, path))
            except OSError:
                continue
        seen = set()
        for _, path in sorted(candidates, reverse=True)[:50]:
            try:
                record = json.loads(path.read_bytes())
            except (OSError, ValueError, RecursionError):
                continue
            if not isinstance(record, dict) or not isinstance(run_id := record.get("run_id"), str):
                continue
            for key, index, baseline, ratio in _pairs(record):
                if (run_id, index) in seen:
                    continue
                seen.add((run_id, index))
                self.samples[key][run_id].append((baseline, ratio))

    def estimate(self, model: str, role: str, baseline: int) -> InputEstimate:
        history = self.samples.get((model, role), {})
        same_band, nearby, long_task = defaultdict(list), defaultdict(list), defaultdict(list)
        band = _band(baseline)
        for run_id, samples in history.items():
            for size, ratio in samples:
                if _band(size) == band:
                    same_band[run_id].append(ratio)
                if abs(size - baseline) <= baseline * _NEARBY_SIZE_TOLERANCE:
                    nearby[run_id].append(ratio)
                if role in _LONG_SCRIPT_TASKS and baseline <= size <= 3 * baseline:
                    long_task[run_id].append(ratio)

        runs, basis, floor = same_band, "history", 0.55
        if len(runs) < _MIN_RUNS or sum(map(len, runs.values())) < _MIN_SAMPLES:
            runs, basis, floor = nearby, "history_nearby", 0.65
        if len(runs) < _MIN_RUNS or sum(map(len, runs.values())) < _MIN_SAMPLES:
            # Long-script evidence was compacted. Borrow only larger samples of
            # the same task and model, with a higher reservation floor.
            runs, basis, floor = long_task, "history_long_task", 0.75
        count = sum(map(len, runs.values()))
        if count < _MIN_SAMPLES or len(runs) < _MIN_RUNS:
            return InputEstimate(baseline)
        # One vote per run prevents retries or fan-out from dominating. The
        # median across runs is resistant to isolated extremes.
        per_run = [median(ratios) for ratios in runs.values()]
        if len(per_run) == 2 and max(per_run) > 1.35 * min(per_run):
            return InputEstimate(baseline)
        typical = median(per_run)
        factor = round(max(floor, min(1.6, typical * 1.2)), 3)
        return InputEstimate(baseline, factor, count, basis)
