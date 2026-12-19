"""The gate: runs the experiment on the configuration in production, and stops a change that makes quality
worse, or makes the agent too expensive or too slow.

In CI (GitHub Actions, langfuse/experiment-action), the action calls experiment(context). On your computer:

    python gate.py                          # checks configs.ACTIVE (or GATE_CONFIG=routed python gate.py)
    python gate.py --config routed          # checks a given configuration
    python gate.py --config routed --approve   # if it passes: saves which tasks passed to baseline.json

Four rules:
1. quality: every metric in thresholds.json is present and within its limit (as in lesson 4);
2. no regression: a task that passed in the approved configuration (baseline.json) must still pass;
3. budget (the challenge of lesson 5): cost per task and p95 latency, from the "perf" section of thresholds.json;
4. fail closed: a missing metric, a missing task, or an evaluator that crashed is a failure, never a pass.

A failure raises RegressionError: in CI the job fails and the action writes the scores in a PR comment.
On your computer the script prints why and exits with code 1. The summary is also written to runs/gate-summary.md.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # the action runs this file directly: find our packages

from langfuse import RegressionError, RunnerContext  # noqa: E402

from evals.experiment import local_items, run  # noqa: E402
from research import sim_cache  # noqa: E402
from research.config import ROOT, RUNS  # noqa: E402
from research.configs import ACTIVE, get_config  # noqa: E402
from research.prompts import ACTIVE as PROMPT  # noqa: E402
from research.tracing import get_langfuse  # noqa: E402

THRESHOLDS = ROOT / "thresholds.json"
BASELINE = ROOT / "baseline.json"
TRIALS = int(os.environ.get("GATE_TRIALS", "3"))


def load_limits() -> tuple[dict, dict]:
    """(quality limits, perf limits) from thresholds.json."""
    raw = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    quality = {k: v for k, v in raw.items() if not k.startswith("_") and k != "perf"}
    perf = {k: v for k, v in raw.get("perf", {}).items() if not k.startswith("_")}
    return quality, perf


def check(summary: dict) -> list[tuple[str, float | None, float | None, str]]:
    """Returns the failures as (metric, value, limit, explanation). Empty = the gate passes."""
    failures = []
    quality, perf = load_limits()
    for metric, rule in quality.items():
        value = (summary["metrics"].get(metric) or {}).get("mean")
        if value is None:
            failures.append((metric, None, rule.get("min", rule.get("max")), "missing: no evaluator produced it"))
        elif "min" in rule and value < rule["min"]:
            failures.append((metric, value, rule["min"], f"{value:.3f} < {rule['min']}"))
        elif "max" in rule and value > rule["max"]:
            failures.append((metric, value, rule["max"], f"{value:.3f} > {rule['max']}"))

    if BASELINE.exists():
        approved = json.loads(BASELINE.read_text(encoding="utf-8"))
        ran = {i["id"]: i for i in summary["items"]}
        missing = [t for t in approved["tasks"] if t not in ran]
        lost = [t for t, ok in approved["tasks"].items() if ok and t in ran and not ran[t]["passed"]]
        if missing:
            failures.append(("baseline", len(missing), 0, f"tasks in the baseline that did not run: {', '.join(missing)}"))
        if lost:
            failures.append(("baseline", len(lost), 0,
                             f"passed in {approved.get('config', '?')} (approved), fail now: {', '.join(lost)}"))

    # Challenge: the budget rule. thresholds.json has a "perf" section, e.g. {"cost_per_task": {"max": ...},
    # "latency_p95": {"max": ...}}. The measured values are in summary["perf"] (bench.py prints them).
    # For each rule: a missing value is a failure (fail closed), and a value above "max" is a failure.
    # Append (metric, value, limit, "<why>") to failures.
    measured = summary.get("perf") or {}
    for metric, rule in perf.items():
        value = measured.get(metric)
        limit = rule.get("max")
        if value is None:
            failures.append((metric, None, limit, "missing: the run did not measure it"))
        elif limit is not None and value > limit:
            failures.append((metric, value, limit, f"{value:.4g} > {limit} (budget)"))
    return failures


def write_summary(summary: dict, failures: list) -> Path:
    cfg = (summary.get("config") or {}).get("name", "?")
    lines = [f"## Research agent gate: configuration {cfg}, prompt {summary['prompt_version']}",
             f"{len(summary['items'])} tasks × {summary['trials']} trials, backend {summary['backend']}. "
             + ("**Passed.**" if not failures else f"**Failed: {len(failures)} rule(s).**"), "",
             "| metric | value | limit |", "|---|---|---|"]
    quality, perf = load_limits()
    for m, rule in quality.items():
        v = (summary["metrics"].get(m) or {}).get("mean")
        bad = any(f[0] == m for f in failures)
        lim = f"≥ {rule['min']}" if "min" in rule else f"≤ {rule['max']}"
        lines.append(f"| {m} | {'—' if v is None else f'{v:.3f}'}{' ❌' if bad else ''} | {lim} |")
    for m, rule in perf.items():
        v = summary["perf"].get(m)
        bad = any(f[0] == m for f in failures)
        lines.append(f"| {m} | {'—' if v is None else f'{v:.4g}'}{' ❌' if bad else ''} | ≤ {rule['max']} |")
    for f in failures:
        if f[0] == "baseline":
            lines.append(f"\n❌ {f[3]}")
    failed = [i for i in summary["items"] if not i["passed"]]
    if failed:
        lines.append("\nTasks that did not pass: " + ", ".join(
            f"{i['id']} ({'; '.join(v for k, v in i['comments'].items() if k in ('vital_covered', 'must_not_say', 'no_fabrication', 'citations_fetched') and not v.startswith('all cited'))})"
            for i in failed))
    RUNS.mkdir(exist_ok=True)
    path = RUNS / "gate-summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    return path


def experiment(context: RunnerContext, config_name: str | None = None):
    """The entry point that langfuse/experiment-action calls."""
    name = config_name or os.environ.get("GATE_CONFIG") or ACTIVE
    config = get_config(name)
    sim_cache.reset()
    data = None if context.data is not None else local_items()   # no dataset_name in CI: the local task files
    result, summary, _ = run(f"gate-{name}", PROMPT, TRIALS, data=data, runner=context, config=config)
    failures = check(summary)
    path = write_summary(summary, failures)
    print(path.read_text(encoding="utf-8"))
    if failures:
        metric, value, limit, why = failures[0]
        raise RegressionError(result=result, metric=metric, value=value, threshold=limit,
                              message="; ".join(f"{m}: {w}" for m, _, _, w in failures))
    return result


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="the configuration to check (default: GATE_CONFIG, or ACTIVE in research/configs.py)")
    ap.add_argument("--approve", action="store_true", help="if the gate passes, save the passing tasks as the baseline")
    a = ap.parse_args()
    name = a.config or os.environ.get("GATE_CONFIG") or ACTIVE
    context = RunnerContext(client=get_langfuse(), data=local_items())
    try:
        experiment(context, name)
    except RegressionError as e:
        print(f"\nGATE FAILED: {e}")
        sys.exit(1)
    print("\nGATE PASSED.")
    if a.approve:
        s = json.loads((RUNS / f"gate-{name}.json").read_text(encoding="utf-8"))
        BASELINE.write_text(json.dumps({"config": name, "prompt_version": s["prompt_version"], "approved_run": s["created"],
                                        "tasks": {i["id"]: i["passed"] for i in s["items"]}},
                                       ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"Saved baseline.json: {sum(i['passed'] for i in s['items'])} of {len(s['items'])} tasks passed in "
              f"{name}. Commit it: it is what the next PRs are compared to.")


if __name__ == "__main__":
    main()
