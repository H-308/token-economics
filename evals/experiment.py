"""Runs one version of the research agent on the dataset, with all the evaluators, as a Langfuse experiment.

Used by run_experiment.py (from the terminal) and by gate.py (in CI). Each task runs TRIALS times inside one
trace; every evaluator runs on every trial, and the item's score is the average over the trials.
The result is also saved to runs/<name>.json, for compare.py and gate.py.
"""
import json
import time
from collections import defaultdict
from pathlib import Path

from langfuse import Evaluation

from evals.code_evaluators import CODE_EVALUATORS
from evals.judges import JUDGE_EVALUATORS
from evals.metrics import METRICS, mean, percentile, stderr, task_passed, trial_passed
from research.agent import research
from research.config import DATASET, LLM_BACKEND, ROOT, RUNS
from research.tracing import get_langfuse, langfuse_online

TASK_FILES = [ROOT / "evals" / "tasks.jsonl", ROOT / "evals" / "my_tasks.jsonl"]


def load_tasks() -> list[dict]:
    tasks = []
    for f in TASK_FILES:
        if not f.exists():
            continue
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                t = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"{f.name}, line {i}: not valid JSON ({e.msg}).")
            if t["id"] in {x["id"] for x in tasks}:
                raise SystemExit(f"{f.name}, line {i}: the id {t['id']} is used twice.")
            tasks.append(t)
    return tasks


def local_items() -> list[dict]:
    return [{"input": t["input"], "expected_output": t["expected_output"],
             "metadata": {**t["metadata"], "task_id": t["id"]}} for t in load_tasks()]


def dataset_items(name: str = DATASET):
    """The hosted dataset if we are online and it exists, otherwise the local task files."""
    if langfuse_online():
        try:
            return get_langfuse().get_dataset(name).items, f"Langfuse dataset {name}"
        except Exception:
            pass
    return local_items(), "local tasks (evals/tasks.jsonl + evals/my_tasks.jsonl)"


def _get(item, field):
    return item.get(field) if isinstance(item, dict) else getattr(item, field, None)


def make_task(prompt_version: str, trials: int, config: dict | None = None):
    def task(*, item, **kwargs):
        meta = _get(item, "metadata") or {}
        question = _get(item, "input")["question"]
        tid = meta.get("task_id", question[:20])
        return {"task_id": tid, "trials": [research(question, prompt_version, seed=(tid, k), config=config)
                                           for k in range(trials)]}
    return task


def per_trial(fn):
    """Runs an evaluator on each trial and averages. The comment comes from the worst trial."""
    def wrapped(*, output, **kwargs):
        values, comments, data_types = defaultdict(list), {}, {}
        for trial in output["trials"]:
            res = fn(output=trial, **kwargs)
            for ev in [res] if isinstance(res, Evaluation) else (res or []):
                values[ev.name].append(float(ev.value))
                if ev.comment and (ev.name not in comments or float(ev.value) < min(values[ev.name][:-1] or [1e9])):
                    comments[ev.name] = ev.comment
        return [Evaluation(name=n, value=round(mean(v), 4), comment=comments.get(n, ""), metadata={"trials": v})
                for n, v in values.items()]
    wrapped.__name__ = fn.__name__
    return wrapped


def mean_of(name: str):
    def run_evaluator(*, item_results, **kwargs):
        xs = [e.value for r in item_results for e in r.evaluations if e.name == name]
        return Evaluation(name=name, value=round(mean(xs), 4)) if xs else []
    return run_evaluator


def pass_rate(*, item_results, **kwargs):
    trials = [_trial_scores(r) for r in item_results]
    if not trials:
        return []
    return [Evaluation(name="task_pass_rate", value=round(mean([float(task_passed(t)) for t in trials]), 4)),
            Evaluation(name="pass_all_trials", value=round(mean([float(all(trial_passed(x) for x in t))
                                                                  for t in trials]), 4))]


def _trial_scores(r) -> list[dict]:
    """item result -> [{metric: value} for each trial]."""
    n = len(r.output["trials"]) if r.output else 0
    out = [dict() for _ in range(n)]
    for e in r.evaluations:
        for k, v in enumerate((e.metadata or {}).get("trials", [])[:n]):
            out[k][e.name] = v
    return out


EVALUATORS = [per_trial(f) for f in CODE_EVALUATORS + JUDGE_EVALUATORS]
RUN_EVALUATORS = [mean_of(m) for m, _ in METRICS] + [pass_rate]


def summarize(result, name: str, prompt_version: str, trials: int, source: str, config: dict | None = None) -> dict:
    items = []
    for r in result.item_results:
        meta = _get(r.item, "metadata") or {}
        scores = {e.name: e.value for e in r.evaluations}
        per = _trial_scores(r)
        items.append({
            "id": (r.output or {}).get("task_id") or meta.get("task_id"),
            "category": meta.get("category"), "answerable": meta.get("answerable", True),
            "scores": scores, "trials": per, "passed": task_passed(per) if per else False,
            "comments": {e.name: e.comment for e in r.evaluations if e.comment},
            "trace_id": r.trace_id,
            "reports": [t["report"] for t in (r.output or {}).get("trials", [])],
        })
    metrics = {}
    for m, _ in METRICS + [("task_pass_rate", "higher"), ("pass_all_trials", "higher")]:
        run_level = next((e.value for e in result.run_evaluations if e.name == m), None)
        xs = [i["scores"][m] for i in items if m in i["scores"]]
        metrics[m] = {"mean": run_level if run_level is not None else mean(xs), "se": stderr(xs), "n": len(xs)}
    every = [t for i in items for t in i["trials"]]
    lat = [t["latency_s"] for t in every if "latency_s" in t]
    perf = {"cost_per_task": mean([t["cost_usd"] for t in every if "cost_usd" in t]),
            "latency_p50": percentile(lat, 50), "latency_p95": percentile(lat, 95),
            "cache_read_share": mean([t["cache_read_share"] for t in every if "cache_read_share" in t]),
            "prefix_hit": mean([t["prefix_hit"] for t in every if "prefix_hit" in t]),
            "on_haiku": mean([t["on_haiku"] for t in every if "on_haiku" in t]),
            "escalated": mean([t["escalated"] for t in every if "escalated" in t])}
    return {"name": name, "prompt_version": prompt_version, "trials": trials, "backend": LLM_BACKEND,
            "config": config, "perf": perf,
            "source": source, "created": time.strftime("%Y-%m-%d %H:%M"),
            "experiment_url": getattr(result, "experiment_url", None) or getattr(result, "dataset_run_url", None),
            "metrics": metrics, "items": items}


def run(name: str, prompt_version: str, trials: int = 3, data=None, runner=None, quiet: bool = False,
        config: dict | None = None) -> tuple:
    """Runs the experiment and saves runs/<name>.json. `runner` is a RunnerContext in CI, else the Langfuse client."""
    if data is None and runner is None:
        data, source = dataset_items()
    else:
        source = "CI dataset" if data is None else "given data"
    lf = runner or get_langfuse()
    cname = (config or {}).get("name", "baseline")
    kwargs = dict(name=name, description=f"research agent, config {cname}, prompt {prompt_version}, {trials} trials, "
                                         f"{LLM_BACKEND}",
                  task=make_task(prompt_version, trials, config), evaluators=EVALUATORS, run_evaluators=RUN_EVALUATORS,
                  max_concurrency=8, metadata={"prompt_version": prompt_version, "backend": LLM_BACKEND,
                                               "config": cname})
    if data is not None:
        kwargs["data"] = data
    t0 = time.time()
    result = lf.run_experiment(**kwargs)
    get_langfuse().flush()
    summary = summarize(result, name, prompt_version, trials, source, config)
    summary["seconds"] = round(time.time() - t0, 1)
    RUNS.mkdir(exist_ok=True)
    path = RUNS / f"{name}.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return result, summary, path


def load_run(name_or_path: str) -> dict:
    p = Path(name_or_path)
    if not p.exists():
        p = RUNS / f"{name_or_path.removesuffix('.json')}.json"
    if not p.exists():
        raise SystemExit(f"No run named {name_or_path}. Runs: {', '.join(x.stem for x in RUNS.glob('*.json') if x.stem != 'judge_cache') or 'none yet'}")
    return json.loads(p.read_text(encoding="utf-8"))
