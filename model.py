import torch
import transformers

from utility import RUNTIME


MODEL = RUNTIME["model"]
REVISION = RUNTIME["revision"]


def load_tokenizer():
    return transformers.AutoTokenizer.from_pretrained(
        MODEL, revision=REVISION, padding_side="left"
    )


def load_model(adapter="none", training=False):
    model = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=REVISION,
        device_map={"": 0},
        dtype=torch.float32 if training else torch.float16,
    )
    if training:
        return model
    if str(adapter) != "none":
        import peft

        model = peft.PeftModel.from_pretrained(
            model, adapter).merge_and_unload()
    return model.eval()
