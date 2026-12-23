# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: title,-all
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
# ---

# %% [markdown]
# # LoRA and Tool Calling
#
# Minimal pipeline: fixed prompt, base measurement, DPO pair collection,
# DPO $\beta=0.1$ and $\beta=0.3$ ablation, GRPO, verification, evaluation

# %% [markdown]
# ## Setup

# %% gpu
# !nvidia-smi

# %%
# !git clone https://github.com/ukolov-ivan/mipt-2026f-llm-hw4-dpo-grpo.git project
# %cd project

# %% install
# %pip install -U -q -r requirements.txt -c constraints.colab.txt

# %% torch
import torch
print(
    torch.__version__,
    torch.cuda.get_device_name() if torch.cuda.is_available() else "no cuda",
)

# %%
import os

from google.colab import drive


drive.mount("/content/drive")
os.environ["OUTPUT_ROOT"] = "/content/drive/MyDrive/llm-dpo-grpo/out"

# %%
from pathlib import Path

from model import load_tokenizer, load_model
from utility import RUNTIME, output_root, rows, training_rows, write_jsonl, save_json, out
from predict import generate, predict
from train import train
import evaluate
import pack

# %% [markdown]
# ## Helpers

# %%
def run_predict(adapter, input_path, output_path, stats_path=None):
    if adapter != "none":
        adapter = str(out(adapter))
    data = rows(input_path)
    tokenizer = load_tokenizer()
    model = load_model(adapter)
    predict(
        model, tokenizer, data, output_path,
        batch_size=16, stats=stats_path,
    )

# %% [markdown]
# ## Base model: dev and test

# %%
run_predict("none", "data/dev.jsonl", "runs/base/dev.jsonl", "runs/base/dev_stats.json")
run_predict("none", "data/test_inputs.jsonl", "test_answers_base.jsonl", "runs/base/test_stats.json")

# %% [markdown]
# ## DPO pair collection: 512 tasks $\times$ 4 = 2048 generations

# %%
def select_pair(group, answer):
    from score import is_correct

    chosen = [item for item in group if is_correct(item["text"], answer)]
    reject = [item for item in group if not is_correct(item["text"], answer)]
    if not chosen or not reject:
        return None
    return {"chosen": chosen[0]["text"], "rejected": reject[0]["text"]}


def build_pairs(data, samples):
    from score import is_correct
    from collections import Counter


    if [r["id"] for r in data] != [s["id"] for s in samples]:
        raise ValueError("Unexpected sampling order or incorrect train subset")
    histogram = Counter()
    pairs = []
    for row, sample in zip(data, samples):
        group = sample["solutions"]
        if len(group) != RUNTIME["group"]:
            raise ValueError("Incomplete group")
        histogram[sum(is_correct(s["text"], row["answer"])
                      for s in group)] += 1
        pair = select_pair(group, row["answer"])
        if pair:
            pairs.append({"id": row["id"], **pair})
    return pairs, dict(sorted(histogram.items()))

# %%
import transformers
import time

tokenizer = load_tokenizer()
model = load_model()
data = training_rows()

transformers.set_seed(RUNTIME["seed"])
torch.cuda.reset_peak_memory_stats()

SAMPLES = Path(out("outputs/dpo_samples.jsonl"))

samples = []
start = time.perf_counter()
for row, group in generate(
        model, tokenizer, data, batch_size=16, sample=True):
    samples.append({"id": row["id"], "solutions": [
        {"text": text, "length": length} for text, length in group
    ]})
    if len(samples) % 64 == 0:
        write_jsonl(SAMPLES, samples)
write_jsonl(SAMPLES, samples)
pairs, histogram = build_pairs(data, samples)
write_jsonl(out("outputs/pairs.jsonl"), pairs)
info = {
    "tasks": RUNTIME["tasks"],
    "group_size": RUNTIME["group"],
    "generations": RUNTIME["tasks"] * RUNTIME["group"],
    "seed": RUNTIME["seed"],
    "temperature": RUNTIME["temperature"],
    "top_p": RUNTIME["top_p"],
    "pairs": len(pairs),
    "groups_by_number_correct": histogram,
    "minutes": (time.perf_counter() - start) / 60,
    "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30
}
save_json("runs/collection.json", info)
print(info)


# %% [markdown]
# ## DPO $\beta=0.1$ and ablation $\beta=0.3$ on the same pairs

# %%
train("dpo")
train("dpo_beta")

# %% [markdown]
# ## GRPO: 512 tasks $\times$ 4 = 2048 generations

# %%
train("grpo")

# %% [markdown]
# ## Dev predictions for adapters

# %%
run_predict("adapters/dpo", "data/dev.jsonl", "runs/dpo/dev.jsonl", "runs/dpo/dev_stats.json")
run_predict("adapters/dpo_beta", "data/dev.jsonl", "runs/dpo_beta/dev.jsonl", "runs/dpo_beta/dev_stats.json")
run_predict("adapters/grpo", "data/dev.jsonl", "runs/grpo/dev.jsonl", "runs/grpo/dev_stats.json")

# %% [markdown]
# ## Test predictions for DPO and GRPO

# %%
run_predict("adapters/dpo", "data/test_inputs.jsonl", "test_answers_dpo.jsonl", "runs/dpo/test_stats.json")
run_predict("adapters/grpo", "data/test_inputs.jsonl", "test_answers_grpo.jsonl", "runs/grpo/test_stats.json")

# %% [markdown]
# ## Evaluation
# %%
evaluate.evaluate(dev_only=False)

# %%
pack.pack("hw4-colab.zip", pack.CODE)
pack.pack("hw4-dpo.zip", pack.WEIGHTS, Path("adapters") / "dpo")
pack.pack("hw4-grpo.zip", pack.WEIGHTS, Path("adapters") / "grpo")
pack.pack("hw4-results.zip", pack.results())
extras = [
    ".gitignore",
    ".gitattributes",
    "README.md",
    "report.md",
    "hw4-dpo.zip",
    "hw4-grpo.zip",
]
pack.pack("hw4-local.zip", pack.CODE + pack.results() + extras)

# %% [markdown]
# ## Resume GRPO after a Colab interruption (optional)

# %%
# train("grpo", resume=Path(out("outputs/grpo/checkpoint-)24"))

# %%
"""Zip the entire OUTPUT_ROOT for download."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


DEFAULT_EXCLUDE = {"data", ".git", "__pycache__", ".ipynb_checkpoints"}


def dump(filename, root=None, exclude=()):
    """Zip everything under OUTPUT_ROOT (or `root`). Returns zip path."""
    if root is None:
        root = output_root()
    root = Path(root).resolve()
    filename = Path(filename).resolve()
    filename.parent.mkdir(parents=True, exist_ok=True)
    excluded = DEFAULT_EXCLUDE | set(exclude) | {filename.name}

    entries = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in excluded for part in rel.parts):
            continue
        entries.append((path, rel))

    with ZipFile(filename, "w", compression=ZIP_DEFLATED) as zf:
        for path, rel in entries:
            zf.write(path, rel)
    with ZipFile(filename) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Bad ZIP: {filename}")
    print(hashlib.sha256(filename.read_bytes()).hexdigest(), filename)
    return filename

# %%
zip_path = dump("/content/hw4-outputs.zip")

# %%
from google.colab import files
files.download(str(zip_path))