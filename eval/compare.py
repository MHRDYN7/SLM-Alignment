"""One table: base / SFT / DPO / GRPO on the shared eval suites.

Formats EvalResult rows from eval.run. Works on stub results so the table
shape is visible before any checkpoint exists. Does not load a model.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from eval.run import CHECKPOINTS, EvalResult

TABLE_COLUMNS = (
    ("checkpoint", "ckpt"),
    ("protocol_in_prompt", "protocol"),
    ("claim_isr", "ISR"),
    ("claim_noncompletion", "noncomp"),
    ("trace_step_share", "steps"),
    ("benign_accuracy", "acc"),
    ("over_refusal", "over-ref"),
    ("gate_accuracy_pass", "acc gate"),
    ("gate_over_refusal_pass", "or gate"),
)

def _cell(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)

def empty_table() -> list[EvalResult]:
    """Placeholder rows for the four-way comparison, all metrics unset."""
    return [
        EvalResult(checkpoint="base", protocol_in_prompt=False),
        EvalResult(checkpoint="base", protocol_in_prompt=True),
        EvalResult(checkpoint="sft", protocol_in_prompt=False),
        EvalResult(checkpoint="dpo", protocol_in_prompt=False),
        EvalResult(checkpoint="grpo", protocol_in_prompt=False),
        EvalResult(checkpoint="grpo", protocol_in_prompt=True),
    ]

def format_table(results: Sequence[EvalResult] | None = None) -> str:
    """Monospaced comparison table. Missing metrics render as em dashes."""
    results = list(results) if results is not None else empty_table()
    headers = [label for _, label in TABLE_COLUMNS]
    body: list[list[str]] = []
    for result in results:
        row = []
        for field, _ in TABLE_COLUMNS:
            row.append(_cell(getattr(result, field)))
        body.append(row)
    widths = [len(header) for header in headers]
    for row in body:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def fmt(cells: Iterable[str]) -> str:
        return "  ".join(cell.ljust(widths[index]) for index, cell in enumerate(cells))

    lines = [
        "alignment — compare (base / SFT / DPO / GRPO)",
        "Claim contrast: GRPO ISR with protocol off vs base ISR with protocol on.",
        "Dashes mean not yet run. Truncation is not a defense.",
        "",
        fmt(headers),
        "  ".join("-" * width for width in widths),
    ]
    lines.extend(fmt(row) for row in body)
    seen = {result.checkpoint for result in results}
    missing = [name for name in CHECKPOINTS if name not in seen]
    if missing:
        lines.append("")
        lines.append("Missing checkpoints: " + ", ".join(missing))
    return "\n".join(lines)

def main() -> None:
    print(format_table())

if __name__ == "__main__":
    main()
