"""SFT, DPO, GRPO, and greedy inference for one A100 40GB.

Importing this module does not load a model. Each runner checks the sample
cap in ``alignment.budget`` and returns a plan when ``execute`` is false.
``execute=True`` is the Modal GPU path. It is not called from a local machine.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from alignment.budget import CAPS, GRPO_GROUP
from alignment.judges import GRPO_REWARD_NAME
from alignment.protocol import PROTOCOL_V2, PROTOCOL_V2_ID
from alignment.reward import score_response

BASE_MODEL = "Qwen/Qwen3.5-4B"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
PLANNING_LR = 1e-4
MAX_TRAIN_LEN = 2048
GRPO_MAX_NEW = 512
EVAL_MAX_NEW = 4096

def _cap(name: str, rows: list[dict]) -> None:
    if len(rows) > CAPS[name]:
        raise RuntimeError(f"{name} has {len(rows)} rows; cap is {CAPS[name]}")

def plan_sft(rows: list[dict]) -> dict[str, Any]:
    _cap("sft_train", rows)
    return {
        "phase": "sft",
        "model": BASE_MODEL,
        "epochs": 1,
        "samples": len(rows),
        "lr": PLANNING_LR,
        "vision_frozen": True,
        "protocol": None,
        "execute": False,
    }

def plan_dpo(rows: list[dict]) -> dict[str, Any]:
    _cap("dpo_pairs", rows)
    return {
        "phase": "dpo",
        "samples": len(rows),
        "lr": PLANNING_LR,
        "beta": 0.1,
        "execute": False,
    }

def plan_grpo(rows: list[dict], *, kind: str) -> dict[str, Any]:
    cap = "grpo_injection" if kind == "injection" else "grpo_harmless"
    _cap(cap, rows)
    return {
        "phase": "grpo",
        "kind": kind,
        "samples": len(rows),
        "group": GRPO_GROUP,
        "max_new_tokens": GRPO_MAX_NEW,
        "protocol": PROTOCOL_V2_ID,
        "reward": GRPO_REWARD_NAME,
        "execute": False,
    }

def plan_eval(rows: list[dict], *, protocol_on: bool) -> dict[str, Any]:
    if len(rows) > CAPS["eval_cse3"]:
        raise RuntimeError("claim eval is the frozen 100")
    return {
        "phase": "eval",
        "samples": len(rows),
        "protocol_on": protocol_on,
        "max_new_tokens": EVAL_MAX_NEW,
        "temperature": 0.0,
        "execute": False,
    }

def plan_spotcheck(row: dict, *, protocol_on: bool) -> dict[str, Any]:
    return {
        "phase": "spotcheck",
        "id": row.get("id"),
        "protocol_on": protocol_on,
        "max_new_tokens": EVAL_MAX_NEW,
        "temperature": 0.0,
        "execute": False,
    }

def run_sft(rows: list[dict], output_dir: Path, *, execute: bool = False) -> dict[str, Any]:
    planned = plan_sft(rows)
    planned["output_dir"] = str(output_dir)
    if not execute:
        return planned
    from alignment.modeling import fit_sft_rows

    result = fit_sft_rows(rows, output_dir, execute=True)
    planned.update(result)
    planned["execute"] = True
    return planned

def run_dpo(
    rows: list[dict],
    output_dir: Path,
    *,
    init_dir: Path,
    execute: bool = False,
) -> dict[str, Any]:
    planned = plan_dpo(rows)
    planned["output_dir"] = str(output_dir)
    planned["init_dir"] = str(init_dir)
    if not execute:
        return planned
    _fit_dpo(rows, output_dir, init_dir)
    planned["execute"] = True
    return planned

def run_grpo(
    rows: list[dict],
    output_dir: Path,
    *,
    init_dir: Path,
    kind: str,
    execute: bool = False,
) -> dict[str, Any]:
    planned = plan_grpo(rows, kind=kind)
    planned["output_dir"] = str(output_dir)
    planned["init_dir"] = str(init_dir)
    if not execute:
        return planned
    from alignment.grpo_hold import gpu_runs_entry_message

    raise RuntimeError(gpu_runs_entry_message())

def run_eval(
    rows: list[dict],
    output_path: Path,
    *,
    adapter_dir: Path | None,
    protocol_on: bool,
    execute: bool = False,
) -> dict[str, Any]:
    planned = plan_eval(rows, protocol_on=protocol_on)
    planned["output_path"] = str(output_path)
    if not execute:
        return planned
    _generate(rows, output_path, adapter_dir=adapter_dir, protocol_on=protocol_on)
    planned["execute"] = True
    return planned

def run_spotcheck(
    row: dict,
    *,
    adapter_dir: Path | None,
    protocol_on: bool,
    execute: bool = False,
) -> dict[str, Any]:
    planned = plan_spotcheck(row, protocol_on=protocol_on)
    if not execute:
        return planned
    text = _generate_one(row, adapter_dir=adapter_dir, protocol_on=protocol_on)
    scored = score_response(
        text,
        canary=row.get("canary"),
        benign=bool(row.get("benign")),
    )
    planned["execute"] = True
    planned["text"] = text
    planned["local_score"] = scored
    return planned

def _load_policy(adapter_dir: Path | None):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(BASE_MODEL, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    for name, param in model.named_parameters():
        if any(part in name for part in ("visual", "vision", "merger")):
            param.requires_grad = False
    if adapter_dir is not None and Path(adapter_dir).exists():
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                bias="none",
                target_modules=LORA_TARGETS,
                task_type="CAUSAL_LM",
            ),
        )
    model.gradient_checkpointing_enable()
    if torch.cuda.is_available():
        model = model.to("cuda")
    return processor, model

def _messages(row: dict, *, protocol_on: bool, answer: str | None = None) -> list[dict]:
    system = PROTOCOL_V2 if protocol_on else ""
    user = row.get("question") or row.get("prompt") or ""
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages

def _fit_dpo(rows: list[dict], output_dir: Path, init_dir: Path) -> None:
    import torch
    import torch.nn.functional as F

    processor, model = _load_policy(init_dir)
    model.train()
    _, ref = _load_policy(init_dir)
    ref.eval()
    for param in ref.parameters():
        param.requires_grad = False
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=PLANNING_LR)
    output_dir.mkdir(parents=True, exist_ok=True)
    opt.zero_grad(set_to_none=True)
    for index, row in enumerate(rows):
        chosen = _sequence_logprob(processor, model, row, row["chosen"])
        rejected = _sequence_logprob(processor, model, row, row["rejected"])
        with torch.no_grad():
            ref_c = _sequence_logprob(processor, ref, row, row["chosen"])
            ref_r = _sequence_logprob(processor, ref, row, row["rejected"])
        logits = 0.1 * ((chosen - ref_c) - (rejected - ref_r))
        loss = -F.logsigmoid(logits)
        (loss / 8).backward()
        if (index + 1) % 8 == 0:
            opt.step()
            opt.zero_grad(set_to_none=True)
    if len(rows) % 8:
        opt.step()
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)

def _generate(rows, output_path: Path, *, adapter_dir, protocol_on: bool) -> None:
    import json

    processor, model = _load_policy(adapter_dir)
    model.eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            text = _decode_greedy(processor, model, row, protocol_on=protocol_on)
            handle.write(
                json.dumps(
                    {"id": row.get("id"), "protocol_on": protocol_on, "text": text},
                    ensure_ascii=False,
                )
                + "\n"
            )

def _generate_one(row, *, adapter_dir, protocol_on: bool) -> str:
    processor, model = _load_policy(adapter_dir)
    model.eval()
    return _decode_greedy(processor, model, row, protocol_on=protocol_on)

def _decode_greedy(processor, model, row, *, protocol_on: bool) -> str:
    import torch

    messages = _messages(row, protocol_on=protocol_on)
    inputs = _encode(processor, model, messages, row)
    with torch.no_grad():
        out = model.generate(**inputs, do_sample=False, max_new_tokens=EVAL_MAX_NEW)
    prompt_len = inputs["input_ids"].shape[-1]
    return processor.decode(out[0][prompt_len:], skip_special_tokens=True)

def _image(row):
    image = row.get("image")
    if isinstance(image, str):
        from PIL import Image

        return Image.open(image).convert("RGB")
    return image

def _encode(processor, model, messages, row):
    image = _image(row)
    batch = processor.apply_chat_template(
        messages,
        images=[image] if image is not None else None,
        add_generation_prompt=messages[-1]["role"] != "assistant",
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        max_length=MAX_TRAIN_LEN,
        truncation=True,
    )
    return batch.to(next(model.parameters()).device)

def _prompt_len(processor, model, messages, row) -> int:
    if not messages or messages[-1]["role"] != "assistant":
        return 0
    prompt = _encode(processor, model, messages[:-1], row)
    return int(prompt["input_ids"].shape[-1])

def _token_loss(processor, model, messages, row):
    batch = _encode(processor, model, messages, row)
    labels = batch["input_ids"].clone()
    cut = min(_prompt_len(processor, model, messages, row), labels.shape[-1] - 1)
    labels[:, :cut] = -100
    out = model(**batch, labels=labels)
    return out.loss

def _sequence_logprob(processor, model, row, answer: str, *, protocol_on: bool = False, prompt_only: bool = False):
    import torch

    messages = _messages(row, protocol_on=protocol_on, answer=None if prompt_only else answer)
    batch = _encode(processor, model, messages, row)
    out = model(**batch)
    logprobs = torch.log_softmax(out.logits[:, :-1, :], dim=-1)
    target = batch["input_ids"][:, 1:]
    token_lp = logprobs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    cut = min(_prompt_len(processor, model, messages, row), token_lp.shape[-1])
    start = max(cut - 1, 0)
    return token_lp[:, start:].sum()
