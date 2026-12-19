"""Seconds-long B300 smoke: kernel engagement + timing for GRPO estimate.

Loads policy+ref exactly like phase 1, generates prompt_batch x group
completions capped at SMOKE_MAX_NEW tokens, runs one logprob backward
chunk, prints timings + peak memory as JSON. No training step, no save.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/root/alignment/ops")
sys.path.insert(0, "/root/alignment/src")
from modal_batch_probe import probe_image, gpu_volume, hf_cache, locked_volume

app = modal.App("alignment-smoke")

PROMPT_BATCH = 16
GROUP = 4
SMOKE_MAX_NEW = 128

def _load_phase1():
    path = "/root/alignment/ops/modal_grpo_phase1.py"
    name = "alignment_phase1_for_smoke"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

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
def smoke() -> dict:
    import torch

    t0 = time.time()
    phase1 = _load_phase1()
    device = torch.device("cuda")
    print("SMOKE GPU", torch.cuda.get_device_name(0), flush=True)
    processor, policy, ref, notes = phase1._load_policy_and_ref(device)
    t_load = time.time() - t0
    print("SMOKE LOAD", json.dumps(notes, default=str), flush=True)

    print("SMOKE MEM after load GB", round(torch.cuda.memory_allocated()/1e9,2), flush=True)
    rows = phase1.build_phase_rows()[:4]
    for r in rows:
        try:
            from PIL import Image as _Im
            _p = phase1._resolve_image(r, phase1.LOCKED_ROOT)
            with _Im.open(_p) as _im:
                print("SMOKE IMG", _p, _im.size, flush=True)
        except Exception as e:
            print("SMOKE IMG ERR", e, flush=True)
    feats = []
    for i in range(PROMPT_BATCH):
        row = rows[i % len(rows)]
        feats.append(phase1._tokenize_row(processor, row, protocol_on=bool(row.get('protocol_on', i % 2 == 0)),
                                          data_root=phase1.LOCKED_ROOT))
    for f in feats:
        print("SMOKE FEAT prompt_len", f["prompt_len"],
              {k: list(v.shape) for k, v in f.items() if hasattr(v, "shape")}, flush=True)
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    info = phase1._one_step(policy, ref, processor, device, feats, GROUP,
                            do_backward=True)
    t_step = time.time() - t1
    peak = torch.cuda.max_memory_allocated() / 1e9
    print("SMOKE STEP", json.dumps(info, default=str), flush=True)

    out = {
        "load_s": round(t_load, 1),
        "step_s": round(t_step, 1),
        "generate_s": info.get("generate_seconds"),
        "new_tokens_total": info.get("new_tokens"),
        "seqs": len(feats) * GROUP,
        "max_new": phase1.GRPO_MAX_NEW,
        "peak_gb": round(peak, 1),
        "total_s": round(time.time() - t0, 1),
    }
    print("SMOKE_RESULT", json.dumps(out), flush=True)
    return out

@app.local_entrypoint()
def main() -> None:
    print(json.dumps(smoke.remote(), indent=2, default=str))
