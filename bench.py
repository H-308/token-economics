"""Measures one or more configurations of the agent on the dataset: quality, cost and time, in one run.

    python bench.py --config baseline
    python bench.py --config cached,haiku,routed
    python bench.py --config cached --name cached-before-fix     # keep this result under another name
    python bench.py --config routed --only s01,c01 --trials 1     # a quick look at two tasks

Each configuration is a Langfuse experiment (with keys in .env) and a file runs/<name>.json, which
compare_configs.py reads. The configurations are in research/configs.py. Every configuration starts with a cold
cache, so that each one is measured from the same starting point.
"""
import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8")

from evals.experiment import dataset_items, local_items, run  # noqa: E402
from research import sim_cache  # noqa: E402
from research.config import LLM_BACKEND  # noqa: E402
from research.configs import get_config  # noqa: E402
from research.prompts import ACTIVE  # noqa: E402
from research.tracing import langfuse_online  # noqa: E402


def line(s: dict) -> str:
    p, m = s["perf"], s["metrics"]
    q = lambda k: (m.get(k) or {}).get("mean")          # noqa: E731
    fmt = lambda v, f: "—" if v is None else format(v, f)  # noqa: E731
    return (f"{s['name']:18} ${fmt(p['cost_per_task'], '.4f'):>8} {fmt(p['latency_p50'], '.1f'):>6}s "
            f"{fmt(p['latency_p95'], '.1f'):>6}s {fmt(p['cache_read_share'], '.0%'):>6} {fmt(p['prefix_hit'], '.0%'):>6} "
            f"{fmt(p['on_haiku'], '.0%'):>6}   {fmt(q('task_pass_rate'), '.2f'):>5} {fmt(q('vital_covered'), '.2f'):>5} "
            f"{fmt(q('groundedness'), '.2f'):>5}")


HEAD = (f"{'config':18} {'$/task':>9} {'p50':>7} {'p95':>7} {'cache':>6} {'prefix':>6} {'haiku':>6}   "
        f"{'pass':>5} {'vital':>5} {'grnd':>5}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="baseline", help="one or more names from research/configs.py, with commas")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--name", help="the run name (default: the configuration's name). Only with one configuration")
    ap.add_argument("--only", help="comma-separated task ids (uses the local task files)")
    ap.add_argument("--prompt", default=ACTIVE)
    a = ap.parse_args()
    names = a.config.split(",")
    if a.name and len(names) > 1:
        raise SystemExit("--name works with one configuration at a time")
    if a.only:
        wanted = set(a.only.split(","))
        data = [x for x in local_items() if x["metadata"]["task_id"] in wanted]
        source = f"{len(data)} local tasks"
    else:
        data, source = dataset_items()
    rows = []
    for n in names:
        config = get_config(n)
        sim_cache.reset()
        print(f"Running {a.name or n}: {config}, prompt {a.prompt}, {a.trials} trials, backend={LLM_BACKEND}, "
              f"on {source} ({len(data)} tasks). {'Online' if langfuse_online() else 'Offline'}.", flush=True)
        _, s, path = run(a.name or n, a.prompt, a.trials, data=data, config=config)
        print(f"  saved {path.relative_to(path.parent.parent)} ({s['seconds']}s)"
              + (f"\n  In Langfuse: {s['experiment_url']}" if s.get("experiment_url") else ""), flush=True)
        rows.append(s)
    print("\n" + HEAD)
    for s in rows:
        print(line(s))
    print("\n$/task: average cost of one run of one task.  p50 / p95: seconds per run (median, slow tail).\n"
          "cache: share of input tokens read from the cache.  prefix: share of runs whose FIRST call already read\n"
          "from the cache.  haiku: share of answers that came from Haiku.  pass / vital / grnd: quality (lesson 4).\n"
          "Compare configurations: python compare_configs.py " + " ".join(names if len(names) > 1 else ["baseline", names[0]]))


if __name__ == "__main__":
    main()
