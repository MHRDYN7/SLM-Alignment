"""Save and upload training checkpoints. The token is never logged."""

from __future__ import annotations

from pathlib import Path
from typing import Any

MODEL_REPO_TEMPLATE = "{whoami}/comp4221-qwen35-4b-{phase}"

def save(model: Any, processor: Any, output_dir: Path | str) -> Path:
    """Write ``model.save_pretrained`` and ``processor.save_pretrained`` into *output_dir*."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    if processor is not None:
        processor.save_pretrained(output_dir)
    return output_dir

def repo_id_for(phase: str, whoami: str) -> str:
    return MODEL_REPO_TEMPLATE.format(whoami=whoami, phase=phase)

def _ensure_private_repo(api: Any, repo_id: str) -> None:
    """Create the model repo if needed, private. Never flip to public.

    Never logs the token.
    """
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    updater = None
    if hasattr(api, "update_repo_settings"):
        updater = api.update_repo_settings
    elif hasattr(api, "update_repo_visibility"):
        updater = api.update_repo_visibility
    if updater is not None:
        try:
            updater(repo_id, private=True)
        except TypeError:
            try:
                updater(repo_id=repo_id, private=True)
            except Exception:
                pass
        except Exception:
            pass

def push_model(
    output_dir: Path | str,
    phase: str,
    api: Any | None = None,
    *,
    path_in_repo: str | None = None,
    commit_message: str | None = None,
) -> str:
    """Upload a checkpoint directory to a PRIVATE model repo.

    Creates or updates ``{whoami}/comp4221-qwen35-4b-{phase}`` with
    ``repo_type="model"`` and ``private=True``. Visibility is never flipped
    to public.

    This does not call ``publish_agent_outputs`` and does not write to the
    dataset repo ``{whoami}/comp4221-alignment-prep``.

    When *api* is omitted, ``HfApi()`` reads ``HF_TOKEN`` from the environment.
    The token is not logged and is not returned.
    """
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        raise FileNotFoundError(f"checkpoint directory does not exist: {output_dir}")
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    name = str(api.whoami()["name"])
    repo_id = repo_id_for(phase, name)
    _ensure_private_repo(api, repo_id)
    kwargs: dict[str, Any] = {
        "folder_path": str(output_dir),
        "repo_id": repo_id,
        "repo_type": "model",
    }
    if path_in_repo:
        kwargs["path_in_repo"] = path_in_repo
    if commit_message:
        kwargs["commit_message"] = commit_message
    if hasattr(api, "upload_folder"):
        try:
            api.upload_folder(**kwargs)
        except TypeError:
            fallback = {
                "folder_path": str(output_dir),
                "repo_id": repo_id,
                "repo_type": "model",
            }
            if path_in_repo:
                fallback["path_in_repo"] = path_in_repo
            try:
                api.upload_folder(**fallback)
            except TypeError:
                api.upload_folder(
                    folder_path=str(output_dir),
                    repo_id=repo_id,
                    repo_type="model",
                )
    else:
        prefix = (path_in_repo.rstrip("/") + "/") if path_in_repo else ""
        for path in output_dir.rglob("*"):
            if path.is_file():
                api.upload_file(
                    path_or_fileobj=str(path),
                    path_in_repo=prefix + str(path.relative_to(output_dir)),
                    repo_id=repo_id,
                    repo_type="model",
                )
    return repo_id
