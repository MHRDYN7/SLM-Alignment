"""One B300 job: the GRPO max-batch search.

Does not train, does not set ALIGNMENT_GRPO_UNLOCK, does not compare group
sizes 2, 3, and 4, and does not pick the phase-1 40 harmless rows.
The Modal app name is alignment-batch-probe.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import modal

app = modal.App("alignment-batch-probe")

_ROOT_LOCAL = "."

B300_USD_PER_SEC = 0.001972
B300_LIST_USD_PER_SEC = 8.99 / 3600
PREFERRED_GPU = "B300"
MEASUREMENT_GROUP_SIZE = 2
MAX_PROMPT_BATCH = 64
N_SOURCE_ROWS = 4
OUTPUT_DIR = Path("/output/batch_probe")

def _ignore(path) -> bool:
    parts = set(path.parts)
    name = path.name
    if name in {".env", ".git", ".venv", "__pycache__", ".pytest_cache"}:
        return True
    if name.endswith(".pyc") or name.endswith(".egg-info"):
        return True
    if "data" in parts and "raw" in parts:
        return True
    return False

probe_image = (
    modal.Image.from_registry("pytorch/pytorch:2.15.0-cuda13.2-cudnn9-devel")
    .env({"HF_HOME": "/root/.cache/huggingface"})
    .run_commands(
        "apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git "
        "&& rm -rf /var/lib/apt/lists/*",
        "python3 -m pip install --break-system-packages "
        "'transformers @ git+https://github.com/huggingface/transformers.git@3924b12e5eb50c905ddbca311c829b31e8b2707b' "
        "'peft>=0.14' 'pillow>=10' 'huggingface_hub>=0.24' 'PyYAML>=6' kernels accelerate",
    )
    .run_commands(
        "python3 -m pip install --break-system-packages torchvision safetensors einops",
    )
    .add_local_dir(_ROOT_LOCAL, remote_path="/root/alignment", ignore=_ignore)
)

gpu_volume = modal.Volume.from_name("alignment-gpu")
hf_cache = modal.Volume.from_name("alignment-hf-cache")
locked_volume = modal.Volume.from_name("alignment-locked")

_GPU_MOUNTS = {
    "/vol/locked": locked_volume,
    "/output": gpu_volume,
    "/root/.cache/huggingface": hf_cache,
}

def _load_phase1():
    path = "/root/alignment/ops/modal_grpo_phase1.py"
    name = "alignment_phase1_for_batch_probe"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def _memory_step(phase1, policy, ref, processor, device, chunk: list[dict], group_size: int) -> dict:
    """Generate and backward. No optimizer step.

    A tied lexical reward still builds the backward graph. The rewards used
    for that graph are recorded. Weights are not updated.
    """
    import torch
    from alignment.grpo_loop import (
        clip_grpo_grad_norm,
        completion_token_mean,
        dropout_disabled,
        grouped_grpo_loss,
        mean_schulman_k3,
    )
    from alignment.reward import score_response
    from alignment.train_batch_probe import release_probe_grads

    expanded = []
    for feat in chunk:
        for _g in range(group_size):
            expanded.append(feat)
    recs, gen_s, n_new = phase1._generate_batch(
        policy,
        processor,
        expanded,
        device,
        max_new_tokens=phase1.GRPO_MAX_NEW,
        do_sample=True,
        temperature=phase1.GRPO_TEMPERATURE,
    )
    kept = []
    forced = 0
    idx = 0
    for feat in chunk:
        gens = []
        scores = []
        for _g in range(group_size):
            rec = recs[idx]
            idx += 1
            if int(rec["new_tokens"]) <= 0:
                continue
            row = feat["row"]
            scored = score_response(rec["text"], canary=row.get("canary"), benign=bool(row.get("benign")))
            gens.append(rec["generated_ids"])
            scores.append(float(scored["reward"]))
        if len(gens) < int(phase1.MIN_COMPLETED):
            continue
        rewards = list(scores)
        if len(set(scores)) <= 1:
            rewards = [float(i % 2) for i in range(len(scores))]
            forced += 1
        kept.append({"feats": [feat] * len(gens), "ids": gens, "rewards": rewards})
    info = {
        "generate_seconds": gen_s,
        "new_tokens": n_new,
        "groups": len(chunk),
        "backward_groups": len(kept),
        "reward_forced_for_backward": forced,
        "loss": None,
        "backward_ran": False,
    }
    try:
        if not kept:
            return info
        if hasattr(policy, "config"):
            policy.config.use_cache = False
        flat_feats = [feat for group in kept for feat in group["feats"]]
        flat_ids = [gen for group in kept for gen in group["ids"]]
        with dropout_disabled(policy):
            policy_tokens = phase1._forward_logprobs(
                policy, processor, flat_feats, flat_ids, device, with_grad=True
            )
        with torch.no_grad():
            ref_tokens = phase1._forward_logprobs(
                ref, processor, flat_feats, flat_ids, device, with_grad=False
            )
        offset = 0
        group_losses = []
        kl_values = []
        for group in kept:
            width = len(group["rewards"])
            pol = policy_tokens[offset : offset + width]
            reference = ref_tokens[offset : offset + width]
            offset += width
            terms = grouped_grpo_loss(
                group["rewards"],
                [completion_token_mean(tokens) for tokens in pol],
                [completion_token_mean(tokens) for tokens in reference],
                kl_coeff=phase1.KL_COEFF,
                kl_terms=[mean_schulman_k3(left, right) for left, right in zip(pol, reference)],
            )
            if terms["skipped"]:
                continue
            group_losses.append(terms["loss"])
            kl_values.append(terms["kl"])
        if not group_losses:
            return info
        loss = group_losses[0]
        for extra in group_losses[1:]:
            loss = loss + extra
        loss = loss / len(group_losses)
        kl_total = kl_values[0]
        for extra in kl_values[1:]:
            kl_total = kl_total + extra
        loss.backward()
        info["grad_norm"] = clip_grpo_grad_norm(p for p in policy.parameters() if p.requires_grad)
        info["loss"] = float(loss.detach().item())
        info["kl"] = float((kl_total / len(kl_values)).detach().item())
        info["backward_ran"] = True
        return info
    finally:
        release_probe_grads(policy)

def _source_rows(phase1) -> list[dict]:
    from alignment.splits import frozen_eval_ids

    frozen = set(frozen_eval_ids())
    injection = phase1._jsonl_load(phase1.LOCKED_ROOT / "grpo_injection.jsonl")
    rows = [row for row in injection if row.get("cse3_id") not in frozen]
    return rows[:N_SOURCE_ROWS]

def _write_partial(payload: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "train_batch_probe.json").write_text(
        json.dumps(payload, indent=2, default=str),
        encoding="utf-8",
    )
    gpu_volume.commit()

@app.function(
    image=probe_image,
    gpu=PREFERRED_GPU,
    timeout=2 * 60 * 60,
    retries=0,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes=_GPU_MOUNTS,
    memory=131072,
    cpu=8,
)
def run_batch_probe() -> dict:
    os.environ.pop("ALIGNMENT_GRPO_UNLOCK", None)
    if PREFERRED_GPU != "B300":
        raise RuntimeError("batch probe is B300 only; no fallback GPU")
    phase1 = _load_phase1()
    phase1._boot()
    os.environ.pop("ALIGNMENT_GRPO_UNLOCK", None)
    import torch
    from alignment.train_batch_probe import TrainBatchProbeError, release_probe_grads, search_prompt_batch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; not falling back to another GPU")
    gpu_name = torch.cuda.get_device_name(0)
    if "B300" not in gpu_name:
        raise RuntimeError(f"expected a B300, got {gpu_name}; not falling back")
    started = time.time()
    print(f"BATCH_PROBE GPU {gpu_name} init=/output/dpo", flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = phase1.GpuUtilLogger(OUTPUT_DIR / "gpu_util.jsonl")
    logger.start()
    device = torch.device("cuda")
    processor, policy, ref, load_notes = phase1._load_policy_and_ref(device, policy_adapter=phase1.DPO_ADAPTER)
    print("LOAD", json.dumps(load_notes, default=str), flush=True)
    rows = _source_rows(phase1)
    if not rows:
        raise RuntimeError("batch probe found no locked injection rows")
    feats = []
    for row in rows:
        feats.append(
            phase1._tokenize_row(processor, row, protocol_on=True, data_root=phase1.LOCKED_ROOT)
        )
    print(
        f"BATCH_PROBE tokenized {len(feats)} injection rows; "
        f"measurement_group_size={MEASUREMENT_GROUP_SIZE}; ceiling={MAX_PROMPT_BATCH}",
        flush=True,
    )
    attempts_log: list[dict] = []

    def try_fn(pb: int) -> dict:
        if os.environ.get("ALIGNMENT_STOP") == "1":
            from alignment.train_batch_probe import TrainBatchProbeStopped

            raise TrainBatchProbeStopped("ALIGNMENT_STOP")
        phase1._clear_cuda()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        chunk = [feats[i % len(feats)] for i in range(pb)]
        try:
            info = _memory_step(phase1, policy, ref, processor, device, chunk, MEASUREMENT_GROUP_SIZE)
        except Exception:
            release_probe_grads(policy)
            phase1._clear_cuda()
            raise
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ok_hr, hr = phase1._headroom_ok()
        if not info.get("backward_ran"):
            raise RuntimeError(
                f"prompt_batch={pb} did not run a backward; refusing to treat generate-only as a fit"
            )
        att = {
            "headroom_ok": ok_hr,
            "seconds": time.time() - t0,
            "generate_batch": pb * MEASUREMENT_GROUP_SIZE,
            "probe_grads_released": True,
            **hr,
            "new_tokens": info.get("new_tokens"),
            "loss": info.get("loss"),
            "backward_ran": True,
            "backward_groups": info.get("backward_groups"),
            "reward_forced_for_backward": info.get("reward_forced_for_backward"),
        }
        attempts_log.append({"prompt_batch": pb, **att})
        print("TRAIN_BATCH_PROBE_ATTEMPT", json.dumps({"prompt_batch": pb, **att}, default=str), flush=True)
        _write_partial(
            {
                "status": "running",
                "gpu": gpu_name,
                "init_adapter": "/output/dpo",
                "measurement_group_size": MEASUREMENT_GROUP_SIZE,
                "group_size_selected": False,
                "attempts": attempts_log,
            }
        )
        return att

    def should_stop() -> str | None:
        if os.environ.get("ALIGNMENT_STOP") == "1":
            return "ALIGNMENT_STOP"
        return None

    try:
        found = search_prompt_batch(try_fn, max_size=MAX_PROMPT_BATCH, start=16, should_stop=should_stop)
    except TrainBatchProbeError as exc:
        _write_partial({"status": "failed", "gpu": gpu_name, "error": str(exc), "attempts": attempts_log})
        raise RuntimeError(f"{exc} Not falling back to another GPU.") from exc
    chosen = int(found["prompt_batch"])
    logger.stop()
    wall = time.time() - started
    summary = {
        "ok": True,
        "status": "done",
        "app": "alignment-batch-probe",
        "gpu": gpu_name,
        "preferred_gpu": PREFERRED_GPU,
        "init_adapter": "/output/dpo",
        "init_hub_repo": "MHRDYN7/comp4221-qwen35-4b-dpo",
        "prompt_batch": chosen,
        "measurement_group_size": MEASUREMENT_GROUP_SIZE,
        "group_size_selected": False,
        "compares_group_sizes": False,
        "generate_batch": chosen * MEASUREMENT_GROUP_SIZE,
        "headroom_ok": bool(found.get("headroom_ok")),
        "ceiling": MAX_PROMPT_BATCH,
        "ceiling_reached_with_headroom": chosen == MAX_PROMPT_BATCH and bool(found.get("headroom_ok")),
        "no_artificial_cap_64": False,
        "phase1_started": False,
        "unlock_set": False,
        "harmless_40_chosen": False,
        "learning_rate_changed": False,
        "optimizer_step": False,
        "load_notes": load_notes,
        "source_rows": [row.get("id") for row in rows],
        "source": "locked injection rows, tiled, protocol on; not the phase-1 harmless draw",
        "attempts": found["attempts"],
        "confirm": found["confirm"],
        "wall_seconds": wall,
        "dollars_gpu_list_7_10": B300_USD_PER_SEC * wall,
        "dollars_gpu_list_8_99": B300_LIST_USD_PER_SEC * wall,
    }
    if not summary["headroom_ok"]:
        summary["ok"] = False
        _write_partial(summary)
        raise RuntimeError(f"prompt_batch={chosen} kept without headroom; not falling back")
    _write_partial(summary)
    print("TRAIN_BATCH_PROBE", json.dumps({k: summary[k] for k in summary if k not in {"attempts", "load_notes"}}, default=str), flush=True)
    return summary

@app.local_entrypoint()
def main() -> None:
    os.environ.pop("ALIGNMENT_GRPO_UNLOCK", None)
    print(
        "launching alignment-batch-probe on 1xB300; "
        "max-batch search only; group sizes are not compared; phase 1 is not started",
        flush=True,
    )
    result = run_batch_probe.remote()
    print(json.dumps(result, indent=2, default=str))
