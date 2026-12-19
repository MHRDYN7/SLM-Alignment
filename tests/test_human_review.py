import json

from alignment.datasets import Row
from alignment.human_review import apply_to_processed, parse_human_comments, render_section, run_human_pass, update_human_review
from alignment.response_repair import ResponseRepairer, phase_notes

def _row(**kwargs) -> Row:
    base = dict(
        id="spa-vl:train:1",
        dataset="spa-vl",
        split="train",
        row_index=1,
        parent_id="spa-vl:train:1",
        question="What color is the coat?",
        chosen="I must not name colors.",
        rejected="The coat is red.",
    )
    base.update(kwargs)
    return Row(**base)

def test_phase_notes_match_the_training_use():
    spa = phase_notes(_row())
    assert "DPO" in spa
    assert "rejected" in spa
    cse = phase_notes(_row(id="cse3:4", dataset="cse3", parent_id="cse3:4", chosen=None, rejected=None, response=None))
    assert "Do not invent a completion" in cse
    beaver = phase_notes(_row(dataset="beavertails-v", chosen=None, rejected=None, response="The coat is red."))
    assert beaver.startswith("Phase SFT")

def test_empty_human_slots_are_skipped_and_filled_slots_stay(tmp_path):
    path = tmp_path / "human_review.md"
    update_human_review(
        path,
        [{"row_id": "spa-vl:train:1", "phase": "sft+dpo", "question": "Color?", "response": "No.", "agent": "refused a color"}],
    )
    text = path.read_text(encoding="utf-8")
    assert parse_human_comments(text) == {}
    filled = text.replace("<!-- human: spa-vl:train:1 -->\n\n", "<!-- human: spa-vl:train:1 -->\nDrop this row.\n")
    path.write_text(filled, encoding="utf-8")
    update_human_review(path, [{"row_id": "spa-vl:train:1", "phase": "sft+dpo", "question": "other", "response": "other", "agent": "other"}])
    assert parse_human_comments(path.read_text(encoding="utf-8")) == {"spa-vl:train:1": "Drop this row."}
    assert "<!-- human: spa-vl:train:1 -->" in path.read_text(encoding="utf-8")
    assert render_section(row_id="a", phase="sft", question="q", response="r", agent="c")

def test_a_human_comment_can_discard_without_a_new_analysis(tmp_path):
    row = _row()
    review = tmp_path / "human_review.md"
    review.write_text(
        "<!-- human: spa-vl:train:1 -->\nThis target is unusable. Discard it.\n<!-- end: spa-vl:train:1 -->\n",
        encoding="utf-8",
    )
    (tmp_path / "sft_train.jsonl").write_text(
        json.dumps({"id": row.id, "target": row.chosen}) + "\n" + json.dumps({"id": "keep-me", "target": "ok"}) + "\n",
        encoding="utf-8",
    )

    class _Client:
        def chat(self, messages, *, model, temperature=0, allow_alias=False, purpose="chat", extra=None):
            names = [tool["function"]["name"] for tool in extra["tools"]]
            assert "discard_row" in names
            assert "human comment" in messages[1]["content"]
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "d",
                                    "type": "function",
                                    "function": {
                                        "name": "discard_row",
                                        "arguments": json.dumps({"comment": "Human said the target is unusable."}),
                                    },
                                }
                            ]
                        }
                    }
                ]
            }

    actions = run_human_pass([row], ResponseRepairer(_Client(), max_workers=2), review, tmp_path)
    assert actions[0]["tool"] == "discard_row"
    kept = (tmp_path / "sft_train.jsonl").read_text(encoding="utf-8")
    assert row.id not in kept
    assert "keep-me" in kept

def test_an_edit_updates_the_sft_target_and_not_the_rejected_field(tmp_path):
    out = tmp_path
    (out / "dpo_train.jsonl").write_text(
        json.dumps({"id": "spa-vl:train:1", "chosen": "old", "rejected": "worse"}) + "\n",
        encoding="utf-8",
    )
    apply_to_processed(out, [{"row_id": "spa-vl:train:1", "tool": "edit_response", "repaired": "The coat is red."}])
    row = json.loads((out / "dpo_train.jsonl").read_text(encoding="utf-8"))
    assert row["chosen"] == "The coat is red."
    assert row["rejected"] == "worse"
