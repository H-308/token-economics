"""Settings. Reads a .env file next to the project (KEY=VALUE lines), without overriding variables that are
already set in the terminal."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


load_env()

LLM_BACKEND = os.environ.get("LLM_BACKEND", "sim")              # sim | anthropic
MODEL = os.environ.get("AGENT_MODEL", "claude-sonnet-5-5")      # the research agent
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "claude-haiku-5-5")  # the judges: a different (and cheaper) model
DATASET = os.environ.get("EVAL_DATASET", "research/ofek-regression")
RUNS = ROOT / "runs"
