"""LoRA training with TRL. Each run starts from the same unmodified base model."""
import argparse
import json
import math
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import transformers
import torch
import datasets
import trl


from utility import ROOT, RUNTIME, rows, save_json, training_rows, write_jsonl, out
from prompt import prompt
from model import MODEL, REVISION, load_tokenizer, load_model
from score import is_correct, extract_answer

TRAIN_CONFIG = json.loads((ROOT / "training.json").read_text(encoding="utf-8"))

BETA = {
    "dpo": TRAIN_CONFIG["dpo"]["beta"],
    "dpo_beta": TRAIN_CONFIG["dpo"]["beta_ablation"],
}
ROLLOUT_BATCH = TRAIN_CONFIG["grpo"]["rollout_batch"]


def lora_config():
    from peft import LoraConfig

    lora_config = TRAIN_CONFIG["lora"]
    return LoraConfig(
        task_type="CAUSAL_LM",
        r=lora_config["r"],
        lora_alpha=lora_config["alpha"],
        target_modules=lora_config["targets"],
        lora_dropout=lora_config["dropout"],
        bias="none",
        revision=REVISION,
    )


def preference_data(tokenizer, problems):
    from score import is_correct

    index = {r["id"]: r for r in problems}
    examples = []
    for pair in rows(out("outputs/pairs.jsonl")):
        row = index[pair["id"]]
        if not is_correct(
                pair["chosen"],
                row["answer"]) or is_correct(
                pair["rejected"],
                row["answer"]):
            raise ValueError(f"Incorrect preference labels: {row['id']}")
        examples.append(dict(prompt=prompt(tokenizer, row["question"]),
                             chosen=pair["chosen"], rejected=pair["rejected"]))
    return examples


def dpo_trainer(name, model, tokenizer, problems, config):
    examples = preference_data(tokenizer, problems)
    print(f"DPO: {len(examples)} pairs", flush=True)
    args = trl.DPOConfig(
        **config, per_device_train_batch_size=1, gradient_accumulation_steps=4,
        learning_rate=1.5e-5, beta=BETA[name],
        loss_type=["sigmoid"],
        max_length=1024, precompute_ref_log_probs=False)
    return trl.DPOTrainer(
        model=model, args=args, processing_class=tokenizer,
        peft_config=lora_config(),
        train_dataset=datasets.Dataset.from_list(examples))


class T4GRPOTrainer(trl.GRPOTrainer):
    # Generation occurs before the loss autocast context in Trainer.
    def _generate_single_turn(self, *args, **kwargs):
        with torch.autocast("cuda", dtype=torch.float16):
            return super()._generate_single_turn(*args, **kwargs)


class Progress(transformers.TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        import zipfile

        path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        archive = out(f"grpo-step-{state.global_step}.zip")
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as archive:
            for file in sorted(path.rglob("*")):
                if file.is_file():
                    archive.write(file)
            archive.write(out("outputs/rollouts.jsonl"))
            archive.write(out("runs/grpo/rewards.jsonl"))
        print("checkpoint file: ", archive, archive.stat().st_size, flush=True)


def grpo_trainer(model, tokenizer, problems, config, rewards, resume):
    def numeric_reward(completions, answer, task_id, trainer_state, **kwargs):
        if len(completions) != ROLLOUT_BATCH:
            raise ValueError(
                "Expected one generation batch per optimizer step on one GPU")
        values = [float(is_correct(text, gold))
                  for text, gold in zip(completions, answer)]
        counts = Counter(task_id)
        if set(counts.values()) != {RUNTIME["group"]}:
            raise ValueError(f"Broken GRPO groups: {counts}")
        step = trainer_state.global_step + 1
        with open(out("outputs/rollouts.jsonl"), "a", encoding="utf-8") as file:
            for uid, text, value in zip(task_id, completions, values):
                file.write(
                    json.dumps(
                        dict(
                            step=step, task_id=uid, text=text, reward=value),
                        ensure_ascii=False) + "\n")
        rewards.append(
            dict(
                step=step, reward=sum(values) / len(values),
                n=len(values),
                formatted=sum(
                    extract_answer(s) is not None
                    for s in completions),
                task_ids=list(counts)))
        write_jsonl(out("runs/grpo/rewards.jsonl"), rewards)
        return values

    examples = [
        dict(
            task_id=r["id"],
            prompt=prompt(tokenizer, r["question"]),
            answer=r["answer"]) for r in problems]
    assert len(examples) * RUNTIME["group"] % ROLLOUT_BATCH == 0

    config.update(save_strategy="steps", save_steps=8, save_total_limit=2)
    args = trl.GRPOConfig(
        **config,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=16,
        max_steps=len(examples) * RUNTIME["group"] // ROLLOUT_BATCH,
        learning_rate=1e-5,
        generation_batch_size=ROLLOUT_BATCH,
        num_generations=RUNTIME["group"],
        num_iterations=1,
        max_completion_length=RUNTIME["limit"],
        loss_type="grpo",
        scale_rewards="group",
        beta=0.0,
        temperature=RUNTIME["temperature"],
        top_p=RUNTIME["top_p"],
        top_k=0,
        generation_kwargs={"use_cache": True}
    )

    if resume:
        step = json.loads(
            (resume / "trainer_state.json").read_text(encoding="utf-8"))["global_step"]
        with open(out("runs/grpo/rewards.jsonl"), encoding="utf-8") as file:
            rewards.extend(json.loads(line) for line in file)
        with open(out("outputs/rollouts.jsonl"), encoding="utf-8") as file:
            if len(rewards) != step or sum(
                    1 for _ in file) != step * ROLLOUT_BATCH:
                raise ValueError(
                    "Restore the logs bundled with the checkpoint before resuming")
    else:
        out("outputs/rollouts.jsonl").write_text("", encoding="utf-8")

    return T4GRPOTrainer(
        model=model, args=args, reward_funcs=[numeric_reward],
        train_dataset=datasets.Dataset.from_list(examples),
        processing_class=tokenizer, peft_config=lora_config(),
        callbacks=[Progress()])


def train(name, resume=None):
    torch.set_seed(RUNTIME["seed"])
    out("outputs").mkdir(exist_ok=True)
    # TODO: train config
    config = {"output_dir": out("outputs", name),
              "num_train_epochs": 1,
              "seed": RUNTIME["seed"],
              "data_seed": RUNTIME["seed"],
              "warmup_steps": 4, "lr_scheduler_type": "cosine",
              "max_grad_norm": 1.0, "weight_decay": 0.0, "fp16": True,
              "bf16": False, "gradient_checkpointing": False,
              "report_to": "none", "logging_steps": 1, "save_strategy": "no",
              "disable_tqdm": True, "optim": "adamw_torch_fused",
              "dataloader_num_workers": 0}

    tokenizer = load_tokenizer()
    problems = training_rows()
    model = load_model(training=True)
    rewards = []
    torch.cuda.reset_peak_memory_stats()

    if name == "grpo":
        trainer = grpo_trainer(model, tokenizer, problems,
                               config, rewards, resume)
    else:
        trainer = dpo_trainer(name, model, tokenizer, problems, config)

    trainable = {n: p.numel()
                 for n, p in trainer.model.named_parameters() if p.requires_grad}
    if not trainable or not all("lora_" in n for n in trainable):
        raise RuntimeError("Only LoRA parameters should be trainable")

    initial_scale = 128.0 if name == "dpo" else 16.0
    if trainer.accelerator.scaler is not None:
        scaler = trainer.accelerator.scaler
        scaler.scale(torch.ones((), device="cuda"))
        scaler.update(new_scale=initial_scale)
    print(f"{name} trainable={sum(trainable.values())}", flush=True)

    torch.cuda.synchronize()

    start = time.perf_counter()
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)

    torch.cuda.synchronize()

    session_minutes = (time.perf_counter() - start) / 60
    peak = torch.cuda.max_memory_allocated() / 2**30
    trainer.model.save_pretrained(
        out("adapters", name),
        safe_serialization=True, save_embedding_layers=False)

    if name == "grpo":
        ids = [uid for batch in rewards for uid in batch["task_ids"]]
        if Counter(ids) != Counter(r["id"] for r in problems):
            raise RuntimeError(
                "Rollouts must cover the selected train tasks exactly once")
        generations = sum(b["n"] for b in rewards)
    else:
        collection = json.loads(
            out("runs/collection.json").read_text(encoding="utf-8"))
        generations = collection["generations"]
        if collection["pairs"] != len(trainer.train_dataset):
            raise ValueError("Pair count mismatch")
    if generations != RUNTIME["tasks"] * RUNTIME["group"]:
        raise ValueError("Unexpected generation budget")
    history = trainer.state.log_history

    minutes = session_minutes
    if name == "grpo":
        timings = [h["step_time"] for h in history if "step_time" in h]
        if len(timings) != trainer.state.global_step:
            raise RuntimeError("Incomplete GRPO step times")
        minutes = sum(timings) / 60
    if not all(math.isfinite(entry.get("loss", 0.0)) for entry in history):
        raise FloatingPointError("Nonfinite loss")
    overflow_steps = []
    for entry in history:
        if not math.isfinite(entry.get("grad_norm", 0.0)):
            overflow_steps.append(entry["step"])
            entry["grad_norm"] = None

    metadata = {
        "name": name, "model": MODEL, "revision": REVISION, "train_minutes": minutes,
        "generations": generations, "peak_gib": peak, "steps": trainer.state.global_step,
        "session_minutes": session_minutes, "resumed_from": str(resume) if resume else None,
        "gpu": torch.cuda.get_device_name(), "trainable_params": sum(trainable.values()),
        "initial_scale": initial_scale, "overflow_steps": overflow_steps,
        "seed": RUNTIME["seed"], "lr": trainer.args.learning_rate, "beta": trainer.args.beta,
        "versions": {p: version(p) for p in ("trl", "torch", "transformers", "datasets",
                                             "peft", "accelerate", "fla-core", "kernels")}
    }
    save_json(out("runs", name, "training.json"),
              metadata | {"history": history})
    print("SAVED", metadata, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["dpo", "dpo_beta", "grpo"])
    parser.add_argument(
        "--resume", type=Path,
        help="GRPO checkpoint extracted with its matching logs")
    args = parser.parse_args()
    if args.resume and args.name != "grpo":
        parser.error("--resume is only supported for GRPO")
    train(args.name, args.resume)
