"""Shared config, data, prompt and model helpers."""
import json
import random
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
RUNTIME = json.loads((ROOT / "runtime.json").read_text(encoding="utf-8"))
TRAIN = ROOT / "data/train.jsonl"


def output_root():
    """Directory for all artifacts. Set OUTPUT_ROOT to redirect to Drive."""
    root = Path(os.environ.get("OUTPUT_ROOT", ROOT)).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def out(*parts):
    """Resolve a path under OUTPUT_ROOT."""
    return output_root().joinpath(*parts)


def rows(path):
    with open(path, encoding="utf-8") as file:
        data = [json.loads(line) for line in file if line.strip()]
    if not data or len({r["id"] for r in data}) != len(data):
        raise ValueError(f"{path}")
    return data


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def training_rows(count=RUNTIME["tasks"]):
    pool = rows(TRAIN)
    return random.Random(RUNTIME["seed"]).sample(pool, count)
