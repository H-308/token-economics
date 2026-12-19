"""Small statistics, without numpy: mean, standard error, the paired sign test, and when a task "passes"."""
import math

# The metrics a run reports, in this order. "higher" says which direction is better.
METRICS = [
    ("citation_precision", "higher"), ("citation_recall", "higher"), ("groundedness", "higher"),
    ("coverage", "higher"), ("vital_covered", "higher"), ("no_fabrication", "higher"),
    ("citations_fetched", "higher"), ("primary_share", "higher"), ("must_not_say", "higher"),
    ("abstained", "lower"), ("n_claims", "info"), ("cost_usd", "lower"),
    ("latency_s", "lower"), ("cache_read_share", "higher"), ("prefix_hit", "higher"),
    ("on_haiku", "info"), ("escalated", "info"),
]


def percentile(xs: list[float], q: float) -> float | None:
    """The q-th percentile (0..100), linear between the two nearest values. p50 = the median, p95 = the slow tail."""
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def stderr(xs: list[float]) -> float | None:
    """Standard error of the mean: how much the mean would move if we drew another sample of tasks."""
    if len(xs) < 2:
        return None
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs))


def sign_test(down: int, up: int) -> float:
    """Two-sided p-value: if the change had no effect, how likely is a split at least this lopsided?
    Only tasks that changed count (ties are dropped)."""
    n = down + up
    if n == 0:
        return 1.0
    k = max(down, up)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def trial_passed(trial: dict) -> bool:
    """One run of one task passes when: every citation was opened, nothing it must not say was said, every vital
    fact is there (if the task has facts), and on a question with no source it said so. A metric that does not
    apply to the task is simply absent."""
    for name in ("citations_fetched", "must_not_say", "vital_covered", "no_fabrication"):
        if name in trial and trial[name] < 1.0:
            return False
    return True


def task_passed(trials: list[dict]) -> bool:
    """A task passes when most of its trials pass (2 of 3)."""
    return sum(trial_passed(t) for t in trials) * 2 > len(trials)
