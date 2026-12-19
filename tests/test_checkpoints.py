from pathlib import Path

from alignment.checkpoints import push_model, repo_id_for, save

class FakeApi:
    def __init__(self, name: str = "tester") -> None:
        self.name = name
        self.created = []
        self.uploaded = []
        self.visibility = []

    def whoami(self):
        return {"name": self.name}

    def create_repo(self, repo_id, repo_type="model", private=False, exist_ok=True):
        self.created.append(
            {
                "repo_id": repo_id,
                "repo_type": repo_type,
                "private": private,
                "exist_ok": exist_ok,
            }
        )
        return repo_id

    def upload_folder(self, folder_path, repo_id, repo_type="model", path_in_repo=None, commit_message=None):
        self.uploaded.append(
            {
                "folder_path": folder_path,
                "repo_id": repo_id,
                "repo_type": repo_type,
                "path_in_repo": path_in_repo,
                "commit_message": commit_message,
            }
        )

    def update_repo_settings(self, repo_id, private=False):
        self.visibility.append({"repo_id": repo_id, "private": private})

class FakeModule:
    def __init__(self, label: str) -> None:
        self.label = label
        self.saved = None

    def save_pretrained(self, output_dir):
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        (path / f"{self.label}.txt").write_text(self.label, encoding="utf-8")
        self.saved = path

def test_save_writes_model_and_processor(tmp_path):
    model = FakeModule("model")
    processor = FakeModule("processor")
    out = save(model, processor, tmp_path / "ckpt")
    assert (out / "model.txt").read_text(encoding="utf-8") == "model"
    assert (out / "processor.txt").read_text(encoding="utf-8") == "processor"

def test_push_model_uses_private_model_repo_and_injected_api(tmp_path):
    (tmp_path / "adapter.bin").write_text("x", encoding="utf-8")
    api = FakeApi("mahir")
    repo_id = push_model(tmp_path, "sft", api=api)
    assert repo_id == "mahir/comp4221-qwen35-4b-sft"
    assert repo_id == repo_id_for("sft", "mahir")
    assert api.created[0]["repo_type"] == "model"
    assert api.created[0]["private"] is True
    assert api.visibility[0]["private"] is True
    assert api.uploaded[0]["repo_type"] == "model"
    assert api.uploaded[0]["folder_path"] == str(tmp_path)

def test_push_model_does_not_target_the_prep_dataset(tmp_path):
    (tmp_path / "adapter.bin").write_text("x", encoding="utf-8")
    api = FakeApi("mahir")
    repo_id = push_model(tmp_path, "sft", api=api)
    assert "comp4221-alignment-prep" not in repo_id
    assert all(item["repo_type"] == "model" for item in api.created)

def test_push_model_accepts_path_in_repo_for_midrun_snapshots(tmp_path):
    (tmp_path / "adapter.bin").write_text("x", encoding="utf-8")
    api = FakeApi("mahir")
    repo_id = push_model(tmp_path, "sft", api=api, path_in_repo="snapshots/step-000002")
    assert repo_id == "mahir/comp4221-qwen35-4b-sft"
    assert api.created[0]["private"] is True
    assert api.uploaded[0]["path_in_repo"] == "snapshots/step-000002"
