"""Allow `python -m cesso` execution."""

from cesso.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
