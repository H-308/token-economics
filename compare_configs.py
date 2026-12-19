"""Compares configurations measured with bench.py, and picks one under explicit rules.

    python compare_configs.py baseline cached routed
    python compare_configs.py baseline cached haiku routed cascade --max-p95 12 --max-drop 0.03

1. One row per configuration: cost per task, time (p50, p95), cache, model mix, quality.
2. Quality per category: where a cheaper configuration loses (an average can hide a category that collapsed).
3. Tasks that passed in the first configuration (the reference) and fail in another.
4. The decision: a configuration is allowed if its pass rate is at most --max-drop below the reference, no
   category drops by more than --max-category-drop, and its p95 is within --max-p95 seconds. Of the allowed ones,
   the cheapest wins. The Pareto frontier is marked too: no other configuration is both cheaper and better.
"""
import argparse
import sys
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8")

from evals.experiment import load_run  # noqa: E402
from evals.metrics import mean  # noqa: E402

CATS = ["single", "comparison", "synthesis", "stale", "no_source", "seo_bait"]


def by_category(run: dict) -> dict:
    out = defaultdict(list)
    for i in run["items"]:
        out[i.get("category") or "?"].append(1.0 if i["passed"] else 0.0)
    return {c: mean(v) for c, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run names; the first one is the reference")
    ap.add_argument("--max-drop", type=float, default=0.03, help="largest allowed drop in pass rate vs the reference")
    ap.add_argument("--max-category-drop", type=float, default=0.20,
                    help="largest allowed drop in the pass rate of any one category")
    ap.add_argument("--max-p95", type=float, default=None, help="the latency budget, seconds (p95)")
    a = ap.parse_args()
    runs = [load_run(n) for n in a.runs]
    ref = runs[0]
    q = lambda r, k: (r["metrics"].get(k) or {}).get("mean")  # noqa: E731
    base_cost = ref["perf"]["cost_per_task"]

    print(f"Reference: {ref['name']}.  {len(ref['items'])} tasks × {ref['trials']} trials, backend {ref['backend']}.\n")
    print(f"{'config':18} {'$/task':>9} {'vs ref':>7} {'p50':>6} {'p95':>6} {'cache':>6} {'haiku':>6} {'escal':>6}"
          f"   {'pass':>5} {'vital':>5} {'grnd':>5} {'no_fab':>6}")
    for r in runs:
        p = r["perf"]
        d = (p["cost_per_task"] / base_cost - 1) if base_cost else 0
        f = lambda v, s: "—" if v is None else format(v, s)  # noqa: E731
        print(f"{r['name']:18} ${p['cost_per_task']:8.4f} {d:+7.0%} {f(p['latency_p50'], '.1f'):>5}s "
              f"{f(p['latency_p95'], '.1f'):>5}s {f(p['cache_read_share'], '.0%'):>6} {f(p.get('on_haiku'), '.0%'):>6} "
              f"{f(p.get('escalated'), '.0%'):>6}   {f(q(r, 'task_pass_rate'), '.2f'):>5} "
              f"{f(q(r, 'vital_covered'), '.2f'):>5} {f(q(r, 'groundedness'), '.2f'):>5} {f(q(r, 'no_fabrication'), '.2f'):>6}")

    print(f"\nPass rate by category (tasks in the category)")
    cats = [c for c in CATS if any(c in by_category(r) for r in runs)]
    counts = defaultdict(int)
    for i in ref["items"]:
        counts[i.get("category")] += 1
    print(f"{'config':18} " + " ".join(f"{c[:10] + f' ({counts[c]})':>15}" for c in cats))
    for r in runs:
        bc = by_category(r)
        print(f"{r['name']:18} " + " ".join(f"{bc.get(c, float('nan')):15.2f}" for c in cats))

    ref_items = {i["id"]: i for i in ref["items"]}
    for r in runs[1:]:
        lost = [i["id"] for i in r["items"] if i["id"] in ref_items and ref_items[i["id"]]["passed"] and not i["passed"]]
        won = [i["id"] for i in r["items"] if i["id"] in ref_items and not ref_items[i["id"]]["passed"] and i["passed"]]
        if lost or won:
            print(f"\n{r['name']} vs {ref['name']}: " + (f"now fail: {', '.join(lost)}" if lost else "")
                  + ("; " if lost and won else "") + (f"now pass: {', '.join(won)}" if won else ""))

    # ---- the decision ----
    print("\nThe decision")
    ref_pass, ref_cat = q(ref, "task_pass_rate") or 0, by_category(ref)
    allowed = []
    for r in runs:
        why = []
        pr = q(r, "task_pass_rate") or 0
        if pr < ref_pass - a.max_drop - 1e-9:
            why.append(f"pass rate {pr:.2f} < {ref_pass:.2f} − {a.max_drop}")
        bc = by_category(r)
        bad = [c for c in ref_cat if c in bc and bc[c] < ref_cat[c] - a.max_category_drop - 1e-9]
        if bad:
            why.append("category drop: " + ", ".join(f"{c} {ref_cat[c]:.2f}→{bc[c]:.2f}" for c in bad))
        if a.max_p95 is not None and (r["perf"]["latency_p95"] or 0) > a.max_p95:
            why.append(f"p95 {r['perf']['latency_p95']:.1f}s > {a.max_p95}s")
        if not why:
            allowed.append(r)
        frontier = not any((o["perf"]["cost_per_task"] <= r["perf"]["cost_per_task"]
                            and (q(o, "task_pass_rate") or 0) >= pr) and
                           (o["perf"]["cost_per_task"] < r["perf"]["cost_per_task"] or (q(o, "task_pass_rate") or 0) > pr)
                           for o in runs if o is not r)
        mark = "allowed" if not why else "out: " + "; ".join(why)
        print(f"  {r['name']:18} {'◆ Pareto' if frontier else '        '}  {mark}")
    if allowed:
        best = min(allowed, key=lambda r: r["perf"]["cost_per_task"])
        saved = 1 - best["perf"]["cost_per_task"] / base_cost if base_cost else 0
        print(f"\n→ {best['name']}: the cheapest allowed configuration, {saved:.0%} cheaper than {ref['name']}.")
    else:
        print("\n→ No configuration meets the rules.")


if __name__ == "__main__":
    main()
