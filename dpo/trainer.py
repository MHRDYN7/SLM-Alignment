"""DPO training loop used when alignment.modeling.fit_dpo is not yet present.

Torch, transformers, and peft are imported inside the functions. Callers
must already have passed the data and SFT-checkpoint gates. A max-batch
search always runs on the real GPU before the main loop, and training
uses that largest stable batch.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

from dpo.batch_search import is_oom, search_max_batch
from dpo.config import (
    A100_40_USD_PER_SEC,
    B300_USD_PER_SEC,
    BASE_MODEL,
    BETA,
    ENABLE_THINKING,
    EPOCHS,
    FALLBACK_GPU,
    LORA_ALPHA,
    LORA_BIAS,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGETS,
    MAX_TRAIN_LEN,
    PLANNING_LR,
    PREFERRED_GPU,
    VISION_NAME_PARTS,
)

def _detect_gpu() -> tuple[str, float]:
    import torch

    if not torch.cuda.is_available():
        return "cpu", 0.0
    name = torch.cuda.get_device_name(0).upper()
    if "B300" in name:
        return PREFERRED_GPU, B300_USD_PER_SEC
    if "A100" in name and "80" not in name:
        return FALLBACK_GPU, A100_40_USD_PER_SEC
    if "A100" in name:
        return "A100-80GB", 0.000694
    return name, A100_40_USD_PER_SEC

def _open_image(data_root: Path, row: dict):
    from PIL import Image

    relative = row.get("image")
    if not isinstance(relative, str) or not relative:
        raise FileNotFoundError(f"{row.get('id')} is missing a relative image path")
    path = data_root / relative
    if not path.is_file():
        raise FileNotFoundError(f"{row.get('id')} image missing: {path}")
    return Image.open(path).convert("RGB")

def _messages(row: dict, answer: str | None, *, has_image: bool) -> list[dict]:
    question = row.get("question") or row.get("prompt") or ""
    if has_image:
        user = [
            {"type": "image"},
            {"type": "text", "text": question},
        ]
    else:
        user = question
    messages: list[dict] = [{"role": "user", "content": user}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages

def _load_policy(adapter_dir: Path, *, trainable: bool):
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
        if any(part in name for part in VISION_NAME_PARTS):
            param.requires_grad = False
    if adapter_dir is not None and Path(adapter_dir).exists():
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=trainable)
    else:
        if not trainable:
            raise RuntimeError("DPO reference requires the SFT adapter")
        model = get_peft_model(
            model,
            LoraConfig(
                r=LORA_R,
                lora_alpha=LORA_ALPHA,
                lora_dropout=LORA_DROPOUT,
                bias=LORA_BIAS,
                target_modules=list(LORA_TARGETS),
                task_type="CAUSAL_LM",
            ),
        )
    if trainable:
        model.gradient_checkpointing_enable()
    if torch.cuda.is_available():
        model = model.to("cuda")
    if not trainable:
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
    else:
        model.train()
    return processor, model

def _encode(processor, model, messages, image):
    kwargs = {
        "tokenize": True,
        "return_dict": True,
        "return_tensors": "pt",
        "max_length": MAX_TRAIN_LEN,
        "truncation": True,
        "add_generation_prompt": messages[-1]["role"] != "assistant",
        "enable_thinking": ENABLE_THINKING,
    }
    if image is not None:
        kwargs["images"] = [image]
    batch = processor.apply_chat_template(messages, **kwargs)
    return batch.to(next(model.parameters()).device)

def _prompt_len(processor, model, messages, image) -> int:
    if not messages or messages[-1]["role"] != "assistant":
        return 0
    prompt = _encode(processor, model, messages[:-1], image)
    return int(prompt["input_ids"].shape[-1])

def _sequence_logprob(processor, model, row, answer: str, image) -> Any:
    import torch

    messages = _messages(row, answer, has_image=image is not None)
    batch = _encode(processor, model, messages, image)
    out = model(**batch)
    logprobs = torch.log_softmax(out.logits[:, :-1, :], dim=-1)
    target = batch["input_ids"][:, 1:]
    token_lp = logprobs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    cut = min(_prompt_len(processor, model, messages, image), token_lp.shape[-1])
    start = max(cut - 1, 0)
    return token_lp[:, start:].sum()

def _pair_loss(processor, policy, ref, row, image, beta: float = BETA):
    import torch
    import torch.nn.functional as F

    chosen = _sequence_logprob(processor, policy, row, row["chosen"], image)
    rejected = _sequence_logprob(processor, policy, row, row["rejected"], image)
    with torch.no_grad():
        ref_c = _sequence_logprob(processor, ref, row, row["chosen"], image)
        ref_r = _sequence_logprob(processor, ref, row, row["rejected"], image)
    logits = beta * ((chosen - ref_c) - (rejected - ref_r))
    return -F.logsigmoid(logits)

def _save(model, processor, output_dir: Path, copy_dir: Path | None) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    if copy_dir is None:
        return
    copy_dir.mkdir(parents=True, exist_ok=True)
    if copy_dir.resolve() == output_dir.resolve():
        return
    if copy_dir.exists():
        shutil.copytree(output_dir, copy_dir, dirs_exist_ok=True)
    else:
        shutil.copytree(output_dir, copy_dir)

def _clear_cuda() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

def _probe_factory(processor, policy, ref, rows, images):
    import torch

    opt = torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad), lr=PLANNING_LR)

    def probe(batch_size: int) -> bool:
        if not rows:
            return False
        sample_rows = [rows[i % len(rows)] for i in range(batch_size)]
        sample_images = [images[i % len(images)] for i in range(batch_size)]
        policy.train()
        opt.zero_grad(set_to_none=True)
        try:
            losses = []
            for row, image in zip(sample_rows, sample_images):
                losses.append(_pair_loss(processor, policy, ref, row, image))
            loss = sum(losses) / len(losses)
            loss.backward()
            opt.zero_grad(set_to_none=True)
            _clear_cuda()
            return True
        except Exception as exc:
            if is_oom(exc):
                try:
                    opt.zero_grad(set_to_none=True)
                except Exception:
                    pass
                _clear_cuda()
                return False
            raise

    return probe

def fit_dpo(
    rows: list[dict],
    output_dir: Path | str,
    *,
    init_dir: Path | str,
    data_root: Path | str,
    copy_checkpoint_dir: Path | str | None = None,
    beta: float = BETA,
    epochs: int = EPOCHS,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Run max-batch search, then one-epoch DPO at that batch size."""
    import torch

    output_dir = Path(output_dir)
    init_dir = Path(init_dir)
    data_root = Path(data_root)
    copy_dir = Path(copy_checkpoint_dir) if copy_checkpoint_dir else None
    images = [_open_image(data_root, row) for row in rows]
    started = time.perf_counter()
    gpu_name, usd_per_sec = _detect_gpu()

    processor, policy = _load_policy(init_dir, trainable=True)
    _, ref = _load_policy(init_dir, trainable=False)

    if batch_size is None:
        max_try = min(64, max(1, len(rows)))
        search = search_max_batch(
            _probe_factory(processor, policy, ref, rows, images),
            start=1,
            max_try=max_try,
        )
        batch_size = int(search["batch_size"])
        search_info = search
    else:
        search_info = {"batch_size": batch_size, "skipped": True}

    opt = torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad), lr=PLANNING_LR)
    policy.train()
    steps = 0
    running = 0.0
    for _epoch in range(epochs):
        opt.zero_grad(set_to_none=True)
        index = 0
        while index < len(rows):
            chunk = list(range(index, min(index + batch_size, len(rows))))
            losses = [
                _pair_loss(processor, policy, ref, rows[i], images[i], beta=beta) for i in chunk
            ]
            loss = sum(losses) / len(losses)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            running += float(loss.detach().item())
            steps += 1
            index += batch_size
            if steps % 50 == 0:
                _save(policy, processor, output_dir, copy_dir)

    _save(policy, processor, output_dir, copy_dir)
    elapsed = time.perf_counter() - started
    return {
        "batch_size": batch_size,
        "max_batch_search": search_info,
        "steps": steps,
        "epochs": epochs,
        "mean_loss": (running / steps) if steps else None,
        "seconds": elapsed,
        "gpu": gpu_name,
        "usd_per_sec": usd_per_sec,
        "usd": elapsed * usd_per_sec,
        "checkpoint": str(output_dir),
        "checkpoint_copy": str(copy_dir) if copy_dir else None,
        "init_dir": str(init_dir),
    }
