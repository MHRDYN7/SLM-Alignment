"""The batch probe entry searches one B300 step and does not start phase 1."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "ops/modal_batch_probe.py").read_text(encoding="utf-8")

def test_batch_probe_app_is_b300_only_and_does_not_train():
    assert 'modal.App("alignment-batch-probe")' in TEXT
    assert "alignment-claim-eval" not in TEXT
    assert 'PREFERRED_GPU = "B300"' in TEXT
    assert "gpu=PREFERRED_GPU" in TEXT
    assert "A100" not in TEXT
    assert "build_phase_rows" not in TEXT
    assert "PHASE_HARMLESS_N" not in TEXT
    assert "probe_cells" not in TEXT
    assert "run_phase1" not in TEXT
    assert "run_group_size_probes" not in TEXT
    assert "search_prompt_batch" in TEXT
    assert 'os.environ.pop("ALIGNMENT_GRPO_UNLOCK", None)' in TEXT
    assert "ALIGNMENT_GRPO_UNLOCK=1" not in TEXT
    assert "AdamW" not in TEXT
    assert "1e-4" not in TEXT
    assert "kushagasaur" not in TEXT
    assert "MEASUREMENT_GROUP_SIZE = 2" in TEXT
    assert "group_size_selected" in TEXT
