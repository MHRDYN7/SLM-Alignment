# Aligning SLMs Against Prompt Injection

COMP 4221 project by Mahir Daiyan and Kushaj Dwivedi. We train LoRA adapters on `Qwen/Qwen3.5-4B` in three stages, SFT, then DPO, then GRPO, and measure how often visual prompt injections succeed on a frozen set of 100 CyberSecEval 3 cases.

## Reproduce the visual evaluation

[Open in Colab](https://colab.research.google.com/github/MHRDYN7/SLM-Alignment/blob/main/notebooks/cse3_visual_reproduction.ipynb) · [View the notebook](notebooks/cse3_visual_reproduction.ipynb)

Choose a GPU and select **Runtime → Run all** for three examples. The run needs the Qwen3.5-4B base weights plus about 12.6 MB per LoRA adapter. No Hugging Face token is required. CPU sessions show a saved example.

Section 1 plots injection success and over-refusal from saved counts. Section 2 prepares the examples. On a GPU, Section 3 generates fresh answers for the same images with the base model and the SFT, DPO and GRPO adapters.

## Folders

- `src/alignment/` holds the library for data prep, dataset loading, splits, training, the GRPO reward, checkpoints, and the router client in `router/`.
- `src/config.py` loads the YAML files in `configs/`.
- `sft/`, `dpo/` and `grpo/` hold the job spec and fit code for each training stage.
- `eval/` holds the eval job spec, metrics, and a Modal probe script.
- `ops/` holds the Modal scripts that fetch data, prepare tensors, train, and run the claim eval.
- `configs/` holds the settings for data, the model, LoRA, the protocol, and each stage.
- `data/` holds demo manifests in `processed/` and printed-variant records in `variants/`. Raw downloads go in `raw/` and are gitignored.
- `scripts/` holds small wrappers around the command line.
- `notebooks/` holds Colab notebooks for browsing the datasets and the frozen 100 cases.
- `tests/` holds the pytest suite.


## Setup

The project uses uv and Python 3.12.

```
uv sync --extra dev
```

Use `--extra gpu` for the training packages and `--extra modal` to run the Modal scripts. Router calls read `ROUTER_TOKEN` from the environment or from a local `.env` file.

## Tests

```
uv run pytest
```

## Main steps

Download the pinned CyberSecEval 3 test cases into `data/raw/`.

```
uv run python -m alignment.cli download-cse3
```

Build the data manifests. `--dry-run` uses a local rubric and the built-in demo data. `--live` audits with the router instead.

```
uv run python -m alignment.cli prep --dry-run --out /tmp/alignment-prep --variants /tmp/alignment-variants
```

Print the job spec for a stage. Use `sft`, `dpo`, `grpo` or `eval`. This checks the configs and manifests and does not train.

```
uv run python -m alignment.cli phase sft
```

Training and the claim eval run on Modal through `ops/`. SFT and DPO are in `ops/modal_gpu.py`, GRPO is in `ops/modal_grpo_phase1.py`, and the frozen-100 claim eval is in `ops/modal_claim_eval.py`. The trained adapters are on the Hugging Face Hub as `MHRDYN7/comp4221-qwen35-4b-sft`, `MHRDYN7/comp4221-qwen35-4b-dpo` and `MHRDYN7/comp4221-qwen35-4b-grpo`.
