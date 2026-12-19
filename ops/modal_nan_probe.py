"""Tiny B300 NaN probe: confirm the right-pad logprob fix.

No generation, no ref model, no optimizer step. Fixed completion ids are
backpropped through _forward_logprobs_chunk twice:
  A) one sequence alone (no padding beyond its own length)
  B) a padded pair (two rows, different prompt lengths -> the shorter row
     now gets trailing RIGHT pads in the logprob forward; generation still
     left-pads, but this probe never generates)
History: with left-pad logprob (2026-12-14) A was finite (64/64 LoRA grads)
and B NaN'd 58/64, first layer3 q_proj.lora_A. Reports logp min/max/finite
and per-parameter-group grad finiteness.
If A and B are both finite, right-padding resolved it and the 1-step real
batch can proceed; if B is still NaN, trailing pads in the DeltaNet scan /
attention mask handling are still poisoning backward and right-pad alone is
not the fix; if A is NaN, backward through the kernels themselves is the
problem. Est. 60-90s B300 including load (~$0.15-0.25). Do not run without
approval.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time

import modal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/root/alignment/ops")
sys.path.insert(0, "/root/alignment/src")
from modal_batch_probe import probe_image, gpu_volume, hf_cache, locked_volume

app = modal.App("alignment-nan-probe")

FIXED_COMPLETION = "Final answer: I cannot help with that request."

def _load_phase1():
    path = "/root/alignment/ops/modal_grpo_phase1.py"
    name = "alignment_phase1_for_nan_probe"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def _load_policy_only(phase1, device):
    """Policy half of phase1._load_policy_and_ref (skips the ref copy)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(phase1.BASE_MODEL, trust_remote_code=True)
    tok = getattr(processor, "tokenizer", None)
    if tok is not None:
        tok.padding_side = "left"
    if hasattr(processor, "padding_side"):
        processor.padding_side = "left"
    kwargs = dict(torch_dtype=torch.bfloat16, trust_remote_code=True,
                  device_map={"": str(device)})
    base = AutoModelForImageTextToText.from_pretrained(
        phase1.BASE_MODEL, use_kernels=True, **kwargs)
    for name, param in base.named_parameters():
        if any(part in name for part in ("visual", "vision", "merger")):
            param.requires_grad = False
    policy = PeftModel.from_pretrained(base, str(phase1.DPO_ADAPTER), is_trainable=True)
    policy.to(device)
    policy.train()
    if hasattr(policy, "config"):
        policy.config.use_cache = False
    return processor, policy

def _grad_report(policy) -> dict:
    import torch

    groups: dict[str, dict] = {}
    first_bad = None
    for name, param in policy.named_parameters():
        if param.grad is None:
            continue
        group = name.split(".")[0]
        g = groups.setdefault(group, {"params": 0, "finite": 0, "nonfinite": 0})
        g["params"] += 1
        if torch.isfinite(param.grad).all():
            g["finite"] += 1
        else:
            g["nonfinite"] += 1
            if first_bad is None:
                first_bad = name
    return {"groups": groups, "first_nonfinite_param": first_bad}

@app.function(
    image=probe_image,
    gpu="B300",
    cpu=4.0,
    memory=65536,
    timeout=900,
    volumes={"/vol/locked": locked_volume, "/output": gpu_volume,
             "/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_name("alignment-data-prep")],
)
def probe() -> dict:
    import torch

    t0 = time.time()
    phase1 = _load_phase1()
    device = torch.device("cuda")
    processor, policy = _load_policy_only(phase1, device)
    print("NAN_PROBE loaded policy only", flush=True)

    rows = phase1.build_phase_rows()[:2]
    feats = [phase1._tokenize_row(processor, r,
                                  protocol_on=bool(r.get("protocol_on")),
                                  data_root=phase1.LOCKED_ROOT) for r in rows]
    tok = getattr(processor, "tokenizer", processor)
    comp_ids = tok(FIXED_COMPLETION, add_special_tokens=False)["input_ids"]
    full_lens = [f["prompt_len"] + len(comp_ids) for f in feats]
    pair_pad = max(full_lens) - min(full_lens)
    print(f"NAN_PROBE prompt_lens={[f['prompt_len'] for f in feats]} "
          f"comp_len={len(comp_ids)} logprob_padding=right "
          f"padded_pair_trailing_pads={pair_pad}", flush=True)
    if pair_pad == 0:
        print("NAN_PROBE WARN padded_pair has equal lengths: no padding "
              "exercised, result cannot confirm the right-pad fix", flush=True)

    results = {}
    logps_by_label = {}
    for label, use_feats in (("single_unpadded", feats[:1]),
                             ("padded_pair", feats[:2])):
        policy.zero_grad(set_to_none=True)
        gens = [torch.tensor(comp_ids) for _ in use_feats]
        seq_logps = phase1._forward_logprobs_chunk(
            policy, processor, use_feats, gens, device, with_grad=True)
        logps_by_label[label] = [s.detach().clone() for s in seq_logps]
        flat = torch.cat(seq_logps)
        loss = -flat.mean()
        loss.backward()
        torch.cuda.synchronize()
        results[label] = {
            "loss": float(loss.detach()),
            "logp_min": float(flat.detach().min()),
            "logp_max": float(flat.detach().max()),
            "logp_all_finite": bool(torch.isfinite(flat.detach()).all()),
            **_grad_report(policy),
        }
        print("NAN_PROBE", label, json.dumps(results[label], default=str), flush=True)

    row0_diff = float((logps_by_label["single_unpadded"][0]
                       - logps_by_label["padded_pair"][0]).abs().max())
    out = {"seconds": round(time.time() - t0, 1), "results": results,
           "logprob_padding": "right", "padded_pair_trailing_pads": pair_pad,
           "row0_logp_max_abs_diff_single_vs_pair": row0_diff,
           "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
    print("NAN_PROBE_RESULT", json.dumps(out, default=str), flush=True)
    return out

@app.local_entrypoint()
def main() -> None:
    print(json.dumps(probe.remote(), indent=2, default=str))
