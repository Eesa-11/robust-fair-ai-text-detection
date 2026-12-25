"""All settings in one place. Override any field with an environment variable,
e.g.  set DET_MAX_LEN=512  (Windows)  /  %env DET_MAX_LEN=512  (Colab)."""
import os
from pathlib import Path


def _env(name, default):
    value = os.environ.get(f"DET_{name}")
    return default if value is None else type(default)(value)


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
WORK = ROOT / _env("WORK", "data")
PROCESSED = WORK / "processed"
CACHE = WORK / "cache"
RESULTS = ROOT / _env("RESULTS", "results")

SEEDS = list(range(_env("N_SEEDS", 3)))
SPLIT_SEED = 13          # fixed: every seed and every detector sees the same split

# --- data -----------------------------------------------------------------
MIN_LEN = 50             # RoBERTa tokens
MAX_LEN = _env("MAX_LEN", 256)            # every detector sees the same cropped text
AI_PER_FAMILY = _env("AI_PER_FAMILY", 500)
NATIVE_SPLIT = dict(train=_env("NATIVE_TRAIN", 1400), val=_env("NATIVE_VAL", 600),
                    test=_env("NATIVE_TEST", 1000))
L2_SPLIT = dict(train=_env("L2_TRAIN", 600), val=_env("L2_VAL", 300),
                test=_env("L2_TEST", 1000))
AI_FRACTIONS = dict(train=0.6, val=0.1, test=0.3)

# --- models ---------------------------------------------------------------
ENCODER = _env("ENCODER", "FacebookAI/roberta-base")
PPL_MODEL = _env("PPL_MODEL", "openai-community/gpt2")
TRAIN_LAYERS = _env("TRAIN_LAYERS", 2)    # top encoder layers fine-tuned; 12 = all
EPOCHS = _env("EPOCHS", 2)
BATCH = _env("BATCH", 16)
LR = _env("LR", 5e-5)
HEAD_LR = _env("HEAD_LR", 1e-3)
DRO_ETA = _env("DRO_ETA", 0.05)           # step size of the Group DRO weight update

# Generators are grouped by model family, so that holding one out really removes
# it. (Holding out only "mistral7binstruct_v1" would leave v2 in training.)
FAMILIES = {
    "chat_gpt_moth": "GPT", "radek_500": "GPT", "radekgpt4": "GPT",
    "llama2_chat": "Llama-2", "llama_70b_v1": "Llama-2",
    "NousResearch/Llama-2-7b-chat-hf": "Llama-2",
    "mistral7binstruct_v1": "Mistral", "mistral7binstruct_v2": "Mistral",
    "mistralai/Mistral-7B-Instruct-v0.1": "Mistral",
    "darragh_claude_v6": "Claude", "darragh_claude_v7": "Claude",
    "falcon_180b_v1": "Falcon",
    "kingki19_palm": "PaLM", "palm-text-bison1": "PaLM",
    "cohere-command": "Cohere",
}
FAMILY_NAMES = ["GPT", "Llama-2", "Mistral", "Claude", "Falcon", "PaLM", "Cohere"]
HOLD_OUT = FAMILY_NAMES[:_env("N_HOLD_OUT", 7)]   # families tested as unseen (E2)
