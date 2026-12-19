"""Compares two runs: the metrics side by side, then task by task.

    python compare.py prompt-v1 prompt-v2
    python compare.py prompt-v1 prompt-v2 --metric vital_covered

1. Every metric: mean ± standard error in each run, and the difference.
2. Paired, on one metric (default: coverage): on how many tasks it went down, up, or stayed. Only tasks in both
   runs count. The sign test says how likely a split like this is if the change had no effect at all.
3. The flips: tasks that passed in one run and failed in the other. Open their traces: that is where the story is.
"""
import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8")

from evals.experiment import load_run  # noqa: E402
from evals.metrics import METRICS, sign_test  # noqa: E402
from research.tracing import trace_url  # noqa: E402


def fmt(m: dict | None) -> str:
    if not m or m.get("mean") is None:
        return f"{'—':>15}"
    se = f" ±{m['se']:.3f}" if m.get("se") is not None else "       "
    return f"{m['mean']:7.3f}{se}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--metric", default="coverage")
    args = ap.parse_args()
    a, b = load_run(args.a), load_run(args.b)
    print(f"A = {a['name']} (prompt {a['prompt_version']}, {a['trials']} trials, {a['backend']}, {a['created']})")
    print(f"B = {b['name']} (prompt {b['prompt_version']}, {b['trials']} trials, {b['backend']}, {b['created']})\n")

    print(f"{'metric':20} {'A':>15} {'B':>15} {'B − A':>8}")
    for m, direction in METRICS + [("task_pass_rate", "higher"), ("pass_all_trials", "higher")]:
        ma, mb = a["metrics"].get(m), b["metrics"].get(m)
        if not ma and not mb:
            continue
        diff = ""
        if ma and mb and ma.get("mean") is not None and mb.get("mean") is not None:
            d = mb["mean"] - ma["mean"]
            better = (d > 0) == (direction == "higher") if direction != "info" and abs(d) > 1e-9 else None
            diff = f"{d:+8.3f}" + ("  ↑" if better else "  ↓" if better is False else "")
        print(f"{m:20} {fmt(ma)} {fmt(mb)} {diff}")

    ia, ib = {i["id"]: i for i in a["items"]}, {i["id"]: i for i in b["items"]}
    common = [t for t in ia if t in ib]
    m = args.metric
    pairs = [(t, ia[t]["scores"].get(m), ib[t]["scores"].get(m)) for t in common]
    pairs = [(t, x, y) for t, x, y in pairs if x is not None and y is not None]
    down = [t for t, x, y in pairs if y < x - 1e-9]
    up = [t for t, x, y in pairs if y > x + 1e-9]
    print(f"\nPaired, {m}, on {len(pairs)} tasks in both runs: down {len(down)}, up {len(up)}, "
          f"same {len(pairs) - len(down) - len(up)}.  Sign test p = {sign_test(len(down), len(up)):.3f}")
    if down:
        print(f"  down: {', '.join(down)}")
    if up:
        print(f"  up:   {', '.join(up)}")

    flips = [(t, ia[t]["passed"], ib[t]["passed"]) for t in common if ia[t]["passed"] != ib[t]["passed"]]
    print(f"\nFlips (passed in one run, failed in the other): {len(flips)}")
    for t, pa, pb in flips:
        i = ib[t] if pa else ia[t]       # the run in which it failed
        why = "; ".join(f"{k}: {v}" for k, v in i["comments"].items()
                        if k in ("vital_covered", "must_not_say", "no_fabrication", "citations_fetched") and v
                        and not v.startswith("all cited"))
        side = "A passed, B failed" if pa else "A failed, B passed"
        link = trace_url(i.get("trace_id")) or f"trace {str(i.get('trace_id'))[:12]}"
        print(f"  {t:5} {side:20} {why[:90]}")
        print(f"        {link}")
    only = sorted(set(ia) ^ set(ib))
    if only:
        print(f"\nIn only one of the runs (not compared): {', '.join(only)}")


if __name__ == "__main__":
    main()
