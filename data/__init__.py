"""Deterministic dataset artefacts for the ``optokey-rsi`` experiment.

The generator lives in :mod:`data.generate_dataset`; the generated JSONL splits
are committed under ``data/splits/`` (see ``docs/interfaces.md``).

The package intentionally imports nothing here so that
``python -m data.generate_dataset`` starts quickly (no torch import).
"""

from __future__ import annotations

__all__: list[str] = []
