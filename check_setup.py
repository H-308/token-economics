"""Checks that everything is ready: Python, packages, Langfuse keys, the tasks, and (optionally) the Claude key.

    python check_setup.py
"""
import importlib.util
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
ok = True


def line(good: bool, text: str, fix: str = "") -> None:
    global ok
    ok = ok and good
    print(("  ✓ " if good else "  ✗ ") + text + ("" if good or not fix else f"\n      → {fix}"))


print("Python and packages")
line(sys.version_info >= (3, 10), f"Python {sys.version.split()[0]}", "Python 3.10 or newer is needed")
line(importlib.util.find_spec("langfuse") is not None, "langfuse", "pip install -r requirements.txt")
if importlib.util.find_spec("langfuse"):
    from importlib.metadata import version
    v = version("langfuse")
    line(int(v.split(".")[0]) >= 5, f"langfuse {v}", "pip install -U -r requirements.txt  (version 5 or newer)")

from research.config import LLM_BACKEND, ROOT  # noqa: E402  (reads .env)
from research.tracing import langfuse_online  # noqa: E402

print("\nLangfuse")
if langfuse_online():
    base = os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST") or "https://cloud.langfuse.com"
    print(f"      {base}")
    try:
        from research.tracing import get_langfuse
        line(get_langfuse().auth_check(), "the keys work", "check the keys and the region (EU: https://cloud.langfuse.com, "
             "US: https://us.cloud.langfuse.com)")
    except Exception as e:
        line(False, f"could not reach Langfuse: {e}", "check the internet connection and LANGFUSE_BASE_URL")
else:
    if (ROOT / ".env.txt").exists() and not (ROOT / ".env").exists():
        line(False, "found .env.txt instead of .env", "rename it: ren .env.txt .env  (Mac/Linux: mv .env.txt .env)")
    print("  · no keys: offline mode. Everything runs; the results are in runs/*.json and not in Langfuse.")
    print("    To connect: copy .env.example to .env and fill in the keys from lesson 3.")

print("\nTasks")
try:
    from evals.experiment import load_tasks
    tasks = load_tasks()
    mine = [t for t in tasks if t["id"].startswith("m")]
    print(f"  · {len(tasks)} tasks, {len(mine)} in evals/my_tasks.jsonl (you may replace it with yours from lesson 4).")
except SystemExit as e:
    line(False, str(e), "fix that line in the file")

print("\nModel")
if LLM_BACKEND == "anthropic":
    line(importlib.util.find_spec("anthropic") is not None, "anthropic package", "pip install anthropic")
    line(bool(os.environ.get("ANTHROPIC_API_KEY")), "ANTHROPIC_API_KEY is set", "set it in the terminal or in .env")
else:
    print("  · LLM_BACKEND=sim: the simulated agent and judges. No key and no cost.")

print("\n" + ("Ready." if ok else "Fix the ✗ lines and run again."))
