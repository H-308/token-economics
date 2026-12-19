"""Uploads the tasks (evals/tasks.jsonl and your evals/my_tasks.jsonl) to a Langfuse dataset.

    python build_dataset.py
    python build_dataset.py --name research/ofek-regression

Safe to run again: each task has a fixed id, so running it again updates the items instead of adding copies.
Every change makes a new version of the dataset; in Langfuse you can see them under Datasets.
Needs the Langfuse keys (.env). Offline, the experiments simply use the local files.
"""
import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8")

from evals.experiment import load_tasks  # noqa: E402
from research.config import DATASET  # noqa: E402
from research.tracing import get_langfuse, langfuse_online  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=DATASET)
    a = ap.parse_args()
    tasks = load_tasks()
    print(f"{len(tasks)} tasks: " + ", ".join(f"{c} {sum(t['metadata']['category'] == c for t in tasks)}"
                                          for c in dict.fromkeys(t["metadata"]["category"] for t in tasks)))
    if not langfuse_online():
        sys.exit("No Langfuse keys: nothing to upload. The experiments will use the local files. "
                 "To connect, fill in .env (see README.md).")
    lf = get_langfuse()
    try:
        lf.get_dataset(a.name)
    except Exception:
        lf.create_dataset(name=a.name, description="Research tasks for the Ofek research agent: key facts "
                                                  "(must_cover), what it must not say, preferred sources, known gaps")
    for t in tasks:
        lf.create_dataset_item(
            dataset_name=a.name,
            id=f"ofek-{t['id']}",                       # fixed id: running again updates, not duplicates
            input=t["input"],
            expected_output=t["expected_output"],
            metadata={**t["metadata"], "task_id": t["id"]},
            source_trace_id=t.get("trace_id"),          # a task that came from a production trace
        )
    lf.flush()
    print(f"Uploaded to the dataset {a.name}. In Langfuse: Datasets → {a.name}.")


if __name__ == "__main__":
    main()
