"""Render lichess-bot config.yml cleanly from environment / .env without leaking secrets."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import yaml

DEFAULT_TEMPLATE_PATH = Path(__file__).resolve().parents[3] / "config" / "lichess-bot.yml.template"
DEFAULT_BOOKS_DIR = Path("data/openings")
DEFAULT_ENV_FILE = Path(".env")


class MissingTokenError(RuntimeError):
    """Raised when LICHESS_BOT_TOKEN is missing from environment and local .env."""


def _parse_token_from_env_file(path: Path, env_var: str = "LICHESS_BOT_TOKEN") -> str | None:
    if not path.is_file():
        return None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        if key.strip() == env_var:
            cleaned = val.strip().strip('"').strip("'")
            if cleaned:
                return cleaned
    return None


def _git_common_root() -> Path | None:
    proc = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None
    common_dir = Path(proc.stdout.strip())
    if not common_dir.is_absolute():
        common_dir = (Path.cwd() / common_dir).resolve()
    return common_dir.parent


def resolve_lichess_token(
    env_file: Path | str | None = DEFAULT_ENV_FILE,
    *,
    search_git_common_dir: bool = True,
    env_var: str = "LICHESS_BOT_TOKEN",
) -> str:
    """Resolve a bot token strictly from process env, repo-local .env, or git root .env."""
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        return env_val

    candidates: list[Path] = []
    if env_file is not None:
        candidates.append(Path(env_file))
    if search_git_common_dir:
        root = _git_common_root()
        if root is not None:
            candidates.append(root / ".env")

    for cand in candidates:
        tok = _parse_token_from_env_file(cand, env_var=env_var)
        if tok:
            return tok

    raise MissingTokenError(
        f"{env_var} is not set. Export {env_var} or add "
        f"{env_var}=<your_bot_token> to a gitignored local .env file in this repository."
    )


def discover_polyglot_books(books_dir: Path | str = DEFAULT_BOOKS_DIR) -> list[str]:
    """Return sorted relative/container paths to valid non-empty .bin Polyglot books."""
    p = Path(books_dir)
    if not p.is_dir():
        return []
    books = sorted(
        str(b)
        for b in p.glob("*.bin")
        if b.is_file() and b.stat().st_size >= 16 and b.stat().st_size % 16 == 0
    )
    return books


def render_lichess_config(
    *,
    template_path: Path | str = DEFAULT_TEMPLATE_PATH,
    env_file: Path | str | None = DEFAULT_ENV_FILE,
    token_env_var: str = "LICHESS_BOT_TOKEN",
    books_dir: Path | str = DEFAULT_BOOKS_DIR,
    syzygy_dir: Path | str | None = None,
    engine_dir: str = "/opt/cesso/.venv/bin",
    engine_name: str = "cesso-uci",
    profile: str = "default",
    include_eval_profile: bool = True,
    extra_uci_options: dict[str, object] | None = None,
    threads: int = 1,
    hash_mb: int = 128,
    move_overhead_ms: int = 100,
    ponder: bool = True,
    concurrency: int = 1,
    matchmaking: bool = False,
    challenge_mode: str = "rated",
    min_rating: int = 2200,
    max_rating: int = 2600,
    rating_diff: int | None = None,
    challenge_timeout_min: int = 5,
) -> str:
    """Render a complete lichess-bot YAML configuration string."""
    token = resolve_lichess_token(env_file=env_file, env_var=token_env_var)
    raw = Path(template_path).read_text(encoding="utf-8")
    cfg = yaml.safe_load(raw)

    cfg["token"] = token
    cfg["engine"]["dir"] = engine_dir
    cfg["engine"]["name"] = engine_name
    cfg["engine"]["ponder"] = bool(ponder)
    cfg["engine"]["uci_options"]["Threads"] = int(threads)
    cfg["engine"]["uci_options"]["Hash"] = int(hash_mb)
    cfg["engine"]["uci_options"]["Move Overhead"] = int(move_overhead_ms)
    if include_eval_profile:
        cfg["engine"]["uci_options"]["EvalProfile"] = profile
    else:
        cfg["engine"]["uci_options"].pop("EvalProfile", None)
    if extra_uci_options:
        for k, v in extra_uci_options.items():
            cfg["engine"]["uci_options"][k] = v

    books = discover_polyglot_books(books_dir)
    if books:
        cfg["engine"]["polyglot"]["enabled"] = True
        cfg["engine"]["polyglot"]["book"]["standard"] = books
    else:
        cfg["engine"]["polyglot"]["enabled"] = False
        cfg["engine"]["online_moves"]["lichess_opening_explorer"]["enabled"] = True

    if syzygy_dir and Path(syzygy_dir).is_dir():
        cfg["engine"]["uci_options"]["SyzygyPath"] = str(syzygy_dir)
    else:
        cfg["engine"]["uci_options"].pop("SyzygyPath", None)

    cfg["engine"]["online_moves"]["online_egtb"]["enabled"] = True

    cfg["challenge"]["concurrency"] = int(concurrency)
    cfg["challenge"]["accept_bot"] = True
    cfg["challenge"]["only_bot"] = False
    cfg["challenge"]["modes"] = ["casual", "rated"]

    cfg["matchmaking"]["allow_matchmaking"] = bool(matchmaking)
    cfg["matchmaking"]["challenge_mode"] = challenge_mode
    cfg["matchmaking"]["challenge_timeout"] = max(1, int(challenge_timeout_min))
    cfg["matchmaking"]["opponent_min_rating"] = int(min_rating)
    cfg["matchmaking"]["opponent_max_rating"] = int(max_rating)
    # A relative difference replaces (rather than narrows) absolute bounds upstream.
    if rating_diff is None:
        cfg["matchmaking"].pop("opponent_rating_difference", None)
    else:
        cfg["matchmaking"]["opponent_rating_difference"] = int(rating_diff)

    return yaml.safe_dump(cfg, sort_keys=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render lichess-bot config.yml from env")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rating_diff = os.environ.get("CESSO_RATING_DIFF", "none").strip().lower()
    extra_opts: dict[str, object] = {}
    catfish_risk = os.environ.get("CATFISH_RISK", "").strip()
    if catfish_risk:
        extra_opts["CatfishRisk"] = catfish_risk
    text = render_lichess_config(
        template_path=os.environ.get("CESSO_TEMPLATE_PATH", str(DEFAULT_TEMPLATE_PATH)),
        token_env_var=os.environ.get("CESSO_TOKEN_ENV_VAR", "LICHESS_BOT_TOKEN"),
        books_dir=os.environ.get("CESSO_BOOKS_DIR", "/opt/cesso/data/openings"),
        syzygy_dir=os.environ.get("CESSO_SYZYGY_DIR", "/opt/cesso/data/tablebases/syzygy"),
        engine_dir=os.environ.get("CESSO_ENGINE_DIR", "/opt/cesso/.venv/bin"),
        engine_name=os.environ.get("CESSO_ENGINE_NAME", "cesso-uci"),
        profile=os.environ.get("CESSO_PROFILE", "default"),
        include_eval_profile=os.environ.get("CESSO_INCLUDE_EVAL_PROFILE", "true").lower() in ("1", "true", "yes"),
        extra_uci_options=extra_opts or None,
        threads=int(os.environ.get("CESSO_THREADS", "1")),
        hash_mb=int(os.environ.get("CESSO_HASH", "128")),
        move_overhead_ms=int(os.environ.get("CESSO_MOVE_OVERHEAD", "100")),
        ponder=os.environ.get("CESSO_PONDER", "true").lower() in ("1", "true", "yes"),
        concurrency=int(os.environ.get("CESSO_CONCURRENCY", "1")),
        matchmaking=os.environ.get("CESSO_MATCHMAKING", "false").lower() in ("1", "true", "yes"),
        challenge_mode=os.environ.get("CESSO_MATCHMAKING_MODE", "rated"),
        min_rating=int(os.environ.get("CESSO_MIN_RATING", "2200")),
        max_rating=int(os.environ.get("CESSO_MAX_RATING", "2600")),
        rating_diff=None if rating_diff == "none" else int(rating_diff),
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    os.chmod(out, 0o600)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
