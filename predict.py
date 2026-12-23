import argparse
import time
from pathlib import Path

from utility import RUNTIME, rows, save_json, write_jsonl
from prompt import prompt
from model import load_tokenizer, load_model


def generate(model, tokenizer, data, batch_size=16, sample=False):
    import torch

    group = RUNTIME["group"] if sample else 1
    options = dict(temperature=RUNTIME["temperature"], top_p=RUNTIME["top_p"], top_k=0) if sample else {}
    texts = [prompt(tokenizer, row["question"]) for row in data]
    ids = tokenizer(texts, add_special_tokens=False)["input_ids"]
    start = time.perf_counter()

    for i in range(0, len(data), batch_size):
        batch = tokenizer.pad(
            {"input_ids": ids[i:i + batch_size]},
            padding=True,
            pad_to_multiple_of=16,
            return_tensors="pt",
        ).to(model.device)

        with torch.inference_mode():
            output = model.generate(
                **batch,
                max_new_tokens=RUNTIME["limit"],
                do_sample=sample,
                num_beams=1,
                num_return_sequences=group,
                use_cache=True,
                **options,
                eos_token_id=[tokenizer.eos_token_id, tokenizer.pad_token_id],
                pad_token_id=tokenizer.pad_token_id,
            )

        suffix = output[:, batch["input_ids"].size(1):].cpu()
        decoded_texts = tokenizer.batch_decode(suffix, skip_special_tokens=True)
        lengths = (
            (suffix != tokenizer.pad_token_id)
            & (suffix != tokenizer.eos_token_id)
        ).sum(1).tolist()
        decoded = list(zip(decoded_texts, lengths))

        for j, row in enumerate(data[i:i + batch_size]):
            yield row, decoded[j * group:(j + 1) * group]

        print(
            f"{min(len(data), i + batch_size)}/{len(data)} "
            f"{time.perf_counter() - start:.1f}s",
            flush=True,
        )


def predict(model, tokenizer, data, output, batch_size=16, stats=None):
    import torch
    from score import extract_answer

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    answers, lengths = [], {}

    for row, ((text, length),) in generate(
        model, tokenizer, data, batch_size, sample=False
    ):
        answers.append(
            {"id": row["id"], "text": text, "answer": extract_answer(text)}
        )
        lengths[row["id"]] = length

    write_jsonl(output, answers)
    metrics = {
        "seconds": time.perf_counter() - start,
        "batch_size": batch_size,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "parsed": sum(p["answer"] is not None for p in answers),
        "n": len(answers),
        "mean_tokens": sum(lengths.values()) / len(lengths),
    }
    print(output, metrics, flush=True)
    if stats:
        save_json(stats, metrics | {"tokens": lengths})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, help="PEFT dir | None")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    data = rows(args.input)
    tokenizer = load_tokenizer()
    predict(
        load_model(args.adapter),
        tokenizer,
        data,
        args.output,
        args.batch_size,
        args.stats,
    )


if __name__ == "__main__":
    main()
