"""Reproducible download & validation tooling for Polyglot books and Syzygy tables."""

from __future__ import annotations

import html.parser
import urllib.parse
import urllib.request
from pathlib import Path

import chess.polyglot

BOOK_CATALOG: dict[str, str] = {
    "rodent.bin": "https://raw.githubusercontent.com/gmcheems-org/free-opening-books/main/books/bin/rodent.bin",
    "gm2001.bin": "https://raw.githubusercontent.com/gmcheems-org/free-opening-books/main/books/bin/gm2001.bin",
    "komodo.bin": "https://raw.githubusercontent.com/gmcheems-org/free-opening-books/main/books/bin/komodo.bin",
}
DEFAULT_BOOKS = ("rodent.bin", "gm2001.bin")
SYZYGY_BASE_URL = "http://tablebase.sesse.net/syzygy/3-4-5/"


def _download_file(url: str, dest: Path, timeout: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "cesso/0.2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    return dest


def validate_polyglot_book(path: Path) -> int:
    """Verify file is non-empty, 16-byte aligned, and readable by python-chess Polyglot."""
    size = path.stat().st_size
    if size == 0 or size % 16 != 0:
        raise ValueError(f"Invalid Polyglot book size ({size} bytes) for {path}")
    with chess.polyglot.open_reader(str(path)) as reader:
        entries = list(reader.find_all(chess.Board()))
        if not entries:
            raise ValueError(f"Polyglot book {path} contains no entries for startpos")
    return size


def download_books(
    dest_dir: Path | str = Path("data/openings"),
    book_names: list[str] | tuple[str, ...] | None = None,
) -> list[Path]:
    """Download and validate Polyglot .bin opening books into dest_dir."""
    target_dir = Path(dest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    selected = tuple(book_names) if book_names else DEFAULT_BOOKS
    downloaded: list[Path] = []
    for name in selected:
        if name not in BOOK_CATALOG:
            valid = ", ".join(sorted(BOOK_CATALOG))
            raise ValueError(f"Unknown book '{name}'. Available: {valid}")
        out_path = target_dir / name
        if not out_path.exists() or out_path.stat().st_size == 0:
            _download_file(BOOK_CATALOG[name], out_path)
        validate_polyglot_book(out_path)
        downloaded.append(out_path)
    return downloaded


class _HrefParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            for k, v in attrs:
                if k.lower() == "href" and v:
                    self.hrefs.append(v)


def list_syzygy_files(base_url: str = SYZYGY_BASE_URL, wdl_only: bool = False) -> list[str]:
    """Fetch the 3-4-5 Syzygy directory listing and return matching filenames."""
    req = urllib.request.Request(base_url, headers={"User-Agent": "cesso/0.2.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = resp.read().decode("utf-8", errors="ignore")
    parser = _HrefParser()
    parser.feed(body)
    allowed = (".rtbw",) if wdl_only else (".rtbw", ".rtbz")
    return sorted({h for h in parser.hrefs if h.endswith(allowed) and "/" not in h})


def download_syzygy(
    dest_dir: Path | str = Path("data/tablebases/syzygy"),
    wdl_only: bool = False,
    limit: int | None = None,
) -> list[Path]:
    """Download 3-4-5 piece Syzygy endgame tablebases into dest_dir."""
    target_dir = Path(dest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    names = list_syzygy_files(wdl_only=wdl_only)
    if limit is not None:
        names = names[:limit]
    saved: list[Path] = []
    for fname in names:
        out_path = target_dir / fname
        if not out_path.exists() or out_path.stat().st_size == 0:
            url = urllib.parse.urljoin(SYZYGY_BASE_URL, fname)
            _download_file(url, out_path, timeout=180)
        saved.append(out_path)
    return saved
