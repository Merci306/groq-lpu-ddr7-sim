"""Allow running via `python -m lpu_ddr7`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
