"""Runs one prompt version of the research agent on the dataset, with all the evaluators.

    python run_experiment.py --prompt v1
    python run_experiment.py --prompt v2 --trials 3 --name prompt-v2
    python run_experiment.py --prompt v1 --only s01,u01     # a few tasks, for a quick look

Online (Langfuse keys in .env): the run appears in Langfuse under Datasets (if you ran build_dataset.py) and the
scores on every trace. Offline: everything runs locally. In both cases the result is saved to runs/<name>.json.
"""
import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8")

from evals.experiment import dataset_items, local_items, run  # noqa: E402
from evals.metrics import METRICS  # noqa: E402
from research.config import LLM_BACKEND  # noqa: E402
from research.prompts import ACTIVE  # noqa: E402
from research.tracing import langfuse_online  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default=ACTIVE, help="a key of PROMPTS in research/prompts.py")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--name", help="the run name (default: prompt-<version>)")
    ap.add_argument("--only", help="comma-separated task ids (uses the local task files)")
    a = ap.parse_args()
    name = a.name or f"prompt-{a.prompt}"
    if a.only:
        wanted = set(a.only.split(","))
        data = [x for x in local_items() if x["metadata"]["task_id"] in wanted]
        source = f"{len(data)} local tasks"
    else:
        data, source = dataset_items()
    print(f"Running {name}: prompt {a.prompt}, {a.trials} trials, model={LLM_BACKEND}, on {source} "
          f"({len(data)} tasks). {'Online' if langfuse_online() else 'Offline'}.", flush=True)
    _, s, path = run(name, a.prompt, a.trials, data=data)

    print(f"\n{'metric':22} {'mean':>7} {'±SE':>7}  n")
    for m, direction in METRICS + [("task_pass_rate", "higher"), ("pass_all_trials", "higher")]:
        x = s["metrics"].get(m) or {}
        if x.get("mean") is None:
            continue
        se = f"{x['se']:.3f}" if x.get("se") is not None else ""
        print(f"{m:22} {x['mean']:7.3f} {se:>7}  {x['n']}")
    failed = [i["id"] for i in s["items"] if not i["passed"]]
    print(f"\nTasks that did not pass ({len(failed)}): {', '.join(failed) or 'none'}")
    print(f"Saved: {path.relative_to(path.parent.parent)}  ({s['seconds']}s)")
    if s.get("experiment_url"):
        print(f"In Langfuse: {s['experiment_url']}")


if __name__ == "__main__":
    main()
