"""Upload the agent outputs to a private dataset on the logged-in Hugging Face account.

The token stays in the environment. Image files are not uploaded.
"""

from __future__ import annotations

from pathlib import Path

PUBLISHED_FILES = (
    "response_repairs.jsonl",
    "human_eval.jsonl",
    "hitl_queue.jsonl",
    "human_review.md",
    "human_actions.jsonl",
    "manifest.json",
)

_CARD = """---
license: other
---

# COMP 4221 alignment prep

Private copies of the local agent outputs.

- `response_repairs.jsonl` is the flash-lite edit of a dumb assistant response, with the original beside it.
- `human_eval.jsonl` is the comment and the issue for a row the agent sent to a person.
- `hitl_queue.jsonl` is the audit queue of low-confidence and contradictory rows.
- `manifest.json` is the prep manifest when a live run has finished.

The user question is unchanged. This dataset does not contain generated attack images.
"""

def publish_agent_outputs(out_dir: Path, *, repo_id: str | None = None, api=None) -> str:
    """Create the private dataset if needed and upload whichever output files exist."""
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    if repo_id is None:
        name = str(api.whoami()["name"])
        repo_id = f"{name}/comp4221-alignment-prep"
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    for name in PUBLISHED_FILES:
        path = out_dir / name
        if path.is_file() and path.stat().st_size:
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=name,
                repo_id=repo_id,
                repo_type="dataset",
            )
    card = out_dir / "_hub_card.md"
    card.write_text(_CARD, encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(card),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
    )
    return repo_id
