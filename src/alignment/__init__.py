"""COMP 4221 alignment library.

Data prep, manifests, and the neutral fit helpers live here. Router access
goes through :mod:`alignment.router` only. This package does not import Modal.
``PhaseJob.execute()`` still refuses. The fit entrypoints are ``sft.fit``,
``dpo.fit``, and ``grpo.fit``.
"""

__version__ = "0.1.0"
