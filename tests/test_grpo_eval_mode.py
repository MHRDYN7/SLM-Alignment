import ast, json, pathlib
SRC = pathlib.Path(__file__).parents[1]/"ops"/"modal_claim_eval.py"
text = SRC.read_text()
tree = ast.parse(text)

def const(name):
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t,'id',None)==name for t in n.targets):
            return ast.literal_eval(n.value) if not isinstance(n.value, ast.Call) else None
    return None

def test_past_aligned_constants():
    assert const("MAX_NEW_TOKENS") == 4096
    assert const("ENABLE_THINKING") is False
    assert const("GRPO_BATCH_SIZE") == 64
    assert 'GRPO_ADAPTER = Path("/output/grpo_phase1/full/final/adapter")' in text

def test_grpo_mode_only_bypass():
    assert 'mode == "grpo"' in text
    assert "run_grpo_eval.remote()" in text
    assert "Claim-eval credit deadline has passed" in text

def test_non_clobbering_outputs():
    for name in ("claim_eval_{tag}.jsonl","gpu_util_grpo.jsonl",
                 "claim_eval_grpo_summary.json","grpo_over_refusal"):
        assert name in text
    grpo = text.split("def run_grpo_eval")[1].split("@app.local_entrypoint")[0]
    assert "claim_eval_summary.json\"" not in grpo.replace("claim_eval_grpo_summary.json\"","")
    assert "claim_eval_generations.jsonl" not in grpo
    assert '"gpu_util.jsonl"' not in grpo

def test_no_brevity_no_cap_in_grpo():
    grpo = text.split("def run_grpo_eval")[1]
    assert "thumbnail" not in grpo and "BREVITY" not in grpo
    assert '"brevity": None' in grpo and '"image_cap_px": None' in grpo
    assert "do_sample=False" in grpo

def test_over_refusal_loader():
    assert "eval_over_refusal.jsonl" in text
    assert "!= 32" in text
