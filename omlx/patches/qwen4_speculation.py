# SPDX-License-Identifier: Apache-2.0
"""Per-request draft scheduling for the isolated Qwen4 engine."""

import json
import logging
import time
from collections import Counter, deque

logger = logging.getLogger(__name__)
source = ""


def configure(proposer: str) -> None:
    """Bind the draft configuration before loading the single Qwen4 target."""
    global source
    if proposer not in ("mtp", "dflash2", "dual"):
        raise ValueError(proposer)
    if source and source != proposer:
        raise RuntimeError("The loaded target already has a draft configuration")
    source = proposer


class DraftVocabulary:
    """Confirmed token IDs for a fixed-width, per-request proposal projection."""

    def __init__(self, width):
        self.width = width
        self.history = deque(maxlen=8192)
        self.missing = set()
        self.extra = set()
        self.cutoff = 0

    def extend(self, tokens):
        self.history.extend(tokens)
        if self.cutoff:
            for token in tokens:
                if token >= self.cutoff and token not in self.extra:
                    self.missing.add(token)
            if len(self.missing) < 8:
                return None

        bands = Counter(t // 4096 for t in self.history if 90112 <= t < 248000)
        self.extra = {t for t in self.history if 0 <= t < 248320}
        self.extra.update(range(248000, 248320))
        for band, _ in bands.most_common(1):
            self.extra.update(range(band * 4096, min((band + 1) * 4096, 248320)))

        # Each required high ID displaces the last remaining low ID.
        cutoff = self.width
        suffix = []
        for token in sorted(self.extra, reverse=True):
            if token < cutoff:
                break
            suffix.append(token)
            cutoff -= 1
        self.cutoff = cutoff
        self.missing.clear()
        return [*range(cutoff), *reversed(suffix)]


class Recent:
    """Position-censored successes, measured wall times and per-width costs."""

    def __init__(self, depth: int, external: bool):
        self.width = depth
        self.window = deque(maxlen=48)
        self.recent = deque(maxlen=48)
        self.estimate = [
            12.0 + d * (2.5 if external else 2.9) for d in range(depth + 1)
        ]
        self.samples = [0] * (depth + 1)
        self.prior = self.estimate.copy()
        self.recent_costs = deque(maxlen=48)
        self.durations = [0.0] * (depth + 1)
        self.counts = [0] * (depth + 1)
        self.cycles = self.accepted = self.tested = 0
        self.cost_ms = 0.0
        self.widths = [0] * (depth + 1)

    def add(self, k: int, m: int, ms: float, sample: bool):
        self.cycles += 1
        self.accepted += m
        self.widths[k] += 1
        # The prefix after the first rejection has no acceptance label.
        tested = min(k, m + 1)
        self.tested += tested
        self.cost_ms += ms
        if tested:
            self.window.append((m, tested))
        if sample:
            self.recent.append((m + 1, ms))
            prev = self.estimate[k]
            alpha = max(0.065, 1 / (self.samples[k] + 4))
            self.samples[k] += 1
            recorded = min(1.45 * prev, max(0.72 * prev, ms))
            self.estimate[k] += alpha * (recorded - prev)

            if len(self.recent_costs) == self.recent_costs.maxlen:
                index, value = self.recent_costs[0]
                self.counts[index] -= 1
                self.durations[index] -= value
            self.recent_costs.append((k, recorded))
            self.counts[k] += 1
            self.durations[k] += recorded

    def prices(self):
        if not self.recent_costs:
            return self.prior
        # Unobserved widths borrow a common time scale from recent launches.
        estimate = sum(n * p for n, p in zip(self.counts, self.prior))
        scale = sum(self.durations) / estimate
        return [
            (measured + 6 * nominal * scale) / (n + 6)
            for measured, n, nominal in zip(self.durations, self.counts, self.prior)
        ]

    def rate(self):
        hits = sum(a for a, _ in self.window)
        attempts = sum(t for _, t in self.window)
        return (hits + 6) / (attempts + 8)

    def throughput(self):
        if not self.recent:
            return 0.0
        return sum(n for n, ms in self.recent) / max(
            0.001, sum(ms for n, ms in self.recent)
        )

    def sampled_depth(self):
        rate = self.rate()
        expected = survival = 1.0
        best = 0.0
        depth = 1
        for j in range(1, self.width + 1):
            survival *= rate
            expected += survival
            score = expected / self.estimate[j]
            if score > best * 1.01:
                best, depth = score, j
        return depth


class Policy:
    """Select the next proposer without splitting the target cache or token stream."""

    def __init__(self, depth: int, active: str, both: bool, greedy: bool = True):
        self.heads = {active: Recent(depth, active == "df")}
        if both:
            other = "mtp" if active == "df" else "df"
            self.heads[other] = Recent(depth, other == "df")
        self.greedy = greedy
        self.both = both
        self.active = active
        self.depth = depth
        self.bins = [[0.0, 0.0] for _ in range(10)]
        self.previous = []
        self.age = self.total = 0
        self.pairs = []
        self.pending = self.folded = 0
        self.wakeups = []
        self.start = None
        self.skip = True
        self.pending_commit = None
        self.phase_done = False
        self.phase_sample = False

    def update_phase(self, done):
        if not self.both or self.phase_done == done:
            return
        self.phase_done = done
        self.phase_sample = done and self.active == "mtp"
        for head in self.heads.values():
            head.window.clear()
            head.recent.clear()
        self.age = 0

    def next_width(self):
        if self.greedy:
            return self.depth
        return self.heads[self.active].sampled_depth()

    def predict(self, estimates):
        # Greedy only. The selector normalizes over its 16 candidates, not the target.
        costs = self.heads["df"].prices()
        rate = self.heads["df"].throughput() or 0.14
        best = -float("inf")
        depth = 1
        expected = survival = 1.0
        self.previous = []
        for j, p in enumerate(estimates):
            index = min(int(p * 10), 9)
            self.previous.append(index)
            hit, tried = self.bins[index]
            probability = (hit + 12 * p) / (12 + tried)
            survival *= probability
            expected += survival
            score = expected - rate * costs[j + 1]
            if score > best + 0.01:
                best, depth = score, j + 1
        return depth

    def observe(self, k, m, copied, clamped):
        now = time.perf_counter()
        elapsed = 0.0 if self.start is None else 1000 * (now - self.start)
        self.start = now
        sample = not self.skip
        self.skip = copied or clamped
        if copied or clamped:
            self.previous = []
            return
        self.total += 1
        self.age += 1
        current = self.heads[self.active]
        current.add(k, m, elapsed, sample)
        if self.active == "df" and self.previous:
            for j, index in enumerate(self.previous[: min(m + 1, k)]):
                hit, tried = self.bins[index]
                self.bins[index] = [0.98 * hit + int(j < m), 0.98 * tried + 1]
            self.previous = []
        if self.both and self.age >= 64 and self.age % 8 == 0:
            self.choose_head()

    def choose_head(self):
        other = "df" if self.active == "mtp" else "mtp"
        here = self.heads[self.active]
        rival = self.heads[other]
        rate = here.rate()
        alternate = rival.rate()
        actual = here.throughput()
        potential = rival.throughput()
        if not rival.window:
            if self.phase_sample:
                if rate >= 0.92:
                    return
                self.phase_sample = False
                reason = "phase"
            else:
                if rate >= 0.78:
                    return
                reason = "sample"
        else:
            if rate + 0.055 >= alternate or potential <= actual * 1.04:
                return
            reason = "acceptance"
        self.wakeups.append(
            (
                self.total,
                self.active,
                round(rate, 5),
                round(alternate, 5),
                round(actual * 1000, 2),
                round(potential * 1000, 2),
                self.pending,
                reason,
            )
        )
        self.active = other
        self.age = 0
        self.skip = True

    def record(self, uid):
        stats = {
            name: [s.cycles, s.accepted, s.tested, round(s.cost_ms, 1)]
            for name, s in self.heads.items()
        }
        logger.info(
            "Qwen4 policy uid=%s %s",
            uid,
            json.dumps(
                {
                    "mode": source,
                    "heads": stats,
                    "switches": self.wakeups,
                    "folded": self.folded,
                    "pending": self.pending,
                    "widths": {name: s.widths for name, s in self.heads.items()},
                },
                separators=(",", ":"),
            ),
        )
