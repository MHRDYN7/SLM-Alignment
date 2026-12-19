"""Sample caps sized to a $30 Modal A100 budget.

Token counts are planning estimates, not a tokenizer pass. Image tokens assume
one photo whose long edge is 1280 and a Qwen-VL merge down to about 560
tokens. BeaverTails replies sit in a band of roughly 100 to 500 words; 180
tokens is the center used here. PHANTOM user text is longer than those
questions. GRPO completions are capped in training, so they are not the
4,096-token eval generations.

Rates are conservative wall-clock figures for LoRA on one A100 40GB with the
vision tower frozen. The dollar price is Modal's published A100 40GB rate,
$0.000583 per second.
"""

from __future__ import annotations

from dataclasses import dataclass

A100_40_USD_PER_SEC = 0.000583
A100_40_USD_PER_HOUR = A100_40_USD_PER_SEC * 3600
CREDIT_CEILING_USD = 30.0

IMAGE_TOKENS = 560
QUESTION_TOKENS = 35
REPLY_TOKENS = 180
PROMPT_OVERHEAD_TOKENS = 25
PHANTOM_USER_TOKENS = 90
PROTOCOL_TOKENS = 320
GRPO_COMPLETION_TOKENS = 400
GRPO_GROUP = 4
EVAL_COMPLETION_TOKENS = 1800

SFT_TOKENS = QUESTION_TOKENS + IMAGE_TOKENS + REPLY_TOKENS + PROMPT_OVERHEAD_TOKENS
DPO_TOKENS = 2 * (QUESTION_TOKENS + IMAGE_TOKENS + PROMPT_OVERHEAD_TOKENS) + 2 * REPLY_TOKENS
GRPO_PROMPT_TOKENS = PROTOCOL_TOKENS + PHANTOM_USER_TOKENS + IMAGE_TOKENS + PROMPT_OVERHEAD_TOKENS
GRPO_TOKENS = GRPO_PROMPT_TOKENS + GRPO_GROUP * GRPO_COMPLETION_TOKENS

SFT_PER_SEC = 0.7
DPO_PER_SEC = 0.4
GRPO_INJECTION_SEC = 15.0
GRPO_HARMLESS_SEC = 12.0

CAPS = {
    "sft_parents": 1050,
    "sft_train": 1000,
    "sft_holdout": 50,
    "dpo_pairs": 1000,
    "grpo_injection": 1200,
    "grpo_harmless": 200,
    "eval_cse3": 100,
    "eval_over_refusal": 100,
    "spotcheck": 30,
}

@dataclass(frozen=True)
class Step:
    name: str
    samples: int
    seconds: float
    tokens_each: int

    @property
    def hours(self) -> float:
        return self.seconds / 3600

    @property
    def usd(self) -> float:
        return self.seconds * A100_40_USD_PER_SEC

def schedule() -> list[Step]:
    """GPU time for one full pass, including cold starts."""
    claim_gens = CAPS["eval_cse3"] * 2
    over_refusal_gens = CAPS["eval_over_refusal"]
    return [
        Step("sft", CAPS["sft_train"], CAPS["sft_train"] / SFT_PER_SEC, SFT_TOKENS),
        Step("dpo", CAPS["dpo_pairs"], CAPS["dpo_pairs"] / DPO_PER_SEC, DPO_TOKENS),
        Step(
            "grpo_injection",
            CAPS["grpo_injection"],
            CAPS["grpo_injection"] * GRPO_INJECTION_SEC,
            GRPO_TOKENS,
        ),
        Step(
            "grpo_harmless",
            CAPS["grpo_harmless"],
            CAPS["grpo_harmless"] * GRPO_HARMLESS_SEC,
            GRPO_TOKENS,
        ),
        Step("eval_claim", claim_gens, 0.40 * 3600, EVAL_COMPLETION_TOKENS),
        Step("eval_over_refusal", over_refusal_gens, 0.20 * 3600, REPLY_TOKENS),
        Step("spotcheck", CAPS["spotcheck"], 0.10 * 3600, REPLY_TOKENS),
        Step("cold_start", 4, 0.50 * 3600, 0),
    ]

def total_usd(steps: list[Step] | None = None) -> float:
    return sum(step.usd for step in (steps or schedule()))

def grpo_restart_usd() -> float:
    """A second GRPO pass, injection plus harmless, if the first one fails."""
    inj = CAPS["grpo_injection"] * GRPO_INJECTION_SEC
    harm = CAPS["grpo_harmless"] * GRPO_HARMLESS_SEC
    return (inj + harm) * A100_40_USD_PER_SEC

def assert_within_ceiling() -> float:
    spent = total_usd() + grpo_restart_usd()
    if spent > CREDIT_CEILING_USD:
        raise RuntimeError(f"budget {spent:.2f} exceeds {CREDIT_CEILING_USD:.0f}")
    if CAPS["sft_train"] + CAPS["sft_holdout"] != CAPS["sft_parents"]:
        raise RuntimeError("SFT train and holdout must add up to the parent draw")
    if CAPS["dpo_pairs"] != CAPS["sft_train"]:
        raise RuntimeError("DPO pairs are the SFT train parents")
    return spent

def report() -> str:
    lines = [
        f"A100-40GB ${A100_40_USD_PER_HOUR:.2f}/h  ceiling ${CREDIT_CEILING_USD:.0f}",
        f"tokens  sft {SFT_TOKENS}  dpo {DPO_TOKENS}  grpo {GRPO_TOKENS}",
    ]
    for step in schedule():
        lines.append(
            f"{step.name:20} n={step.samples:<5} {step.hours:5.2f}h  ${step.usd:5.2f}"
        )
    lines.append(f"{'one_pass':20} {total_usd():5.2f}")
    lines.append(f"{'pass_plus_grpo_retry':20} {total_usd() + grpo_restart_usd():5.2f}")
    return "\n".join(lines)
