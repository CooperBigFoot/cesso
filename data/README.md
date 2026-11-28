# data/

Chess data files for `cesso`. This directory is **git-ignored** (`!/data/README.md`) — contents are downloaded locally or inside deployment containers.

## Directory Layout

```text
data/
├── openings/          # Polyglot opening books (.bin) used for live Lichess play
└── tablebases/
    └── syzygy/        # Optional local 3-4-5 piece Syzygy tablebases (.rtbw, .rtbz)
```

## Downloading with Python CLI

```bash
# Download curated Polyglot opening books (rodent.bin, gm2001.bin) into data/openings/
uv run cesso data download-books

# Optional: download komodo.bin too
uv run cesso data download-books --books rodent.bin gm2001.bin komodo.bin

# Optional: download 3-4-5 piece Syzygy tablebases (~378 MB WDL-only or ~974 MB full)
uv run cesso data download-syzygy --wdl-only
```

> **Note:** During Hetzner cloud A/B and baseline benchmarks, opening books and tablebases are kept **disabled** (`openings/benchmark_suite.epd` is used directly) so strength measurements isolate search and evaluation changes. For live Lichess play, `lichess-bot` uses Polyglot books in `data/openings/` (and/or Lichess Opening Explorer) plus built-in Lichess online 7-piece EGTB (`online_egtb`).
