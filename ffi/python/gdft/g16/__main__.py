"""Module CLI entry point for ``python -m gdft.g16`` and the ``g16`` console script."""

from __future__ import annotations

from .runner import main

if __name__ == "__main__":
    raise SystemExit(main())
