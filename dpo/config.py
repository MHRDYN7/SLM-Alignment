"""Locked DPO constants. Demo configs/dpo.yaml is left unchanged."""

from __future__ import annotations

PAIR_REPO = "saferlhf-v/BeaverTails-V"
PAIR_REVISION = "ee19041205c720c0faea575de563de8a6a8f9094"
SOURCE_NAME = "saferlhf-v/BeaverTails-V"
EXCLUDED_CONFIG = "sexual_crimes"
TRAIN_SPLIT = "train"
HELD_OUT_SPLIT = "evaluation"

BASE_MODEL = "Qwen/Qwen3.5-4B"
BETA = 0.1
PLANNING_LR = 1e-4
EPOCHS = 1
MAX_TRAIN_LEN = 2048
VISION_NAME_PARTS = ("visual", "vision", "merger")
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_BIAS = "none"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
PROTOCOL_IN_PROMPT = False
ENABLE_THINKING = False

DEFAULT_DATA_ROOT = "/vol/locked"
DEFAULT_INIT_DIR = "/vol/sft"
DEFAULT_OUTPUT_DIR = "/vol/dpo"
DPO_FILENAMES = ("dpo_pairs.jsonl", "dpo_train.jsonl")
SFT_TRAIN_FILENAME = "sft_train.jsonl"
SFT_HOLDOUT_FILENAME = "sft_holdout.jsonl"

PREFERRED_GPU = "B300"
FALLBACK_GPU = "A100-40GB"
B300_USD_PER_SEC = 0.001972
A100_40_USD_PER_SEC = 0.000583
CREDITS_EXPIRE = "2026-11-30 24:00 Asia/Hong_Kong"

TRANSFORMERS_SHA = "3924b12e5eb50c905ddbca311c829b31e8b2707b"
TRANSFORMERS_INSTALL = (
    "transformers[serving] @ git+https://github.com/huggingface/transformers.git@"
    + TRANSFORMERS_SHA
)
CARD_ALSO_REQUIRED = ("torchvision", "pillow")

ADAPTER_MARKERS = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
    "adapter_model.pt",
)
