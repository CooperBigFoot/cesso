"""Allow invoking the Catfish CLI with `python -m catfish`."""

from catfish.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
