
import pytest
import yaml


def test_lichess_config_rendering_and_defaults(tmp_path, monkeypatch) -> None:
    from cesso.lichess.config import render_lichess_config

    monkeypatch.setenv("LICHESS_BOT_TOKEN", "lip_dummy_test_token_123456")
    books_dir = tmp_path / "openings"
    books_dir.mkdir()
    (books_dir / "test.bin").write_bytes(b"\x00" * 16)

    cfg_text = render_lichess_config(
        books_dir=books_dir,
        profile="sharp",
        threads=2,
        hash_mb=256,
        matchmaking=False,
    )
    cfg = yaml.safe_load(cfg_text)

    assert cfg["token"] == "lip_dummy_test_token_123456"
    assert cfg["engine"]["protocol"] == "uci"
    assert cfg["engine"]["ponder"] is True
    assert cfg["engine"]["online_moves"]["online_egtb"]["enabled"] is True
    assert cfg["engine"]["polyglot"]["enabled"] is True
    assert len(cfg["engine"]["polyglot"]["book"]["standard"]) == 1
    assert cfg["engine"]["uci_options"]["EvalProfile"] == "sharp"
    assert cfg["engine"]["uci_options"]["Threads"] == 2
    assert cfg["engine"]["uci_options"]["Hash"] == 256
    assert cfg["challenge"]["accept_bot"] is True
    assert cfg["challenge"]["only_bot"] is False
    assert set(cfg["challenge"]["modes"]) == {"casual", "rated"}
    assert cfg["matchmaking"]["allow_matchmaking"] is False


def test_lichess_config_matchmaking_and_missing_token(tmp_path, monkeypatch) -> None:
    from cesso.lichess.config import MissingTokenError, render_lichess_config, resolve_lichess_token

    monkeypatch.delenv("LICHESS_BOT_TOKEN", raising=False)
    with pytest.raises(MissingTokenError, match="LICHESS_BOT_TOKEN"):
        resolve_lichess_token(env_file=tmp_path / "nonexistent.env", search_git_common_dir=False)

    monkeypatch.setenv("LICHESS_BOT_TOKEN", "lip_dummy_test_token_123456")
    cfg = yaml.safe_load(
        render_lichess_config(
            ponder=False,
            matchmaking=True,
            challenge_mode="rated",
            min_rating=1500,
            max_rating=2200,
            rating_diff=300,
        )
    )
    assert cfg["engine"]["ponder"] is False
    assert cfg["matchmaking"]["allow_matchmaking"] is True
    assert cfg["matchmaking"]["challenge_mode"] == "rated"
    assert cfg["matchmaking"]["opponent_min_rating"] == 1500
    assert cfg["matchmaking"]["opponent_max_rating"] == 2200
    assert cfg["matchmaking"]["opponent_rating_difference"] == 300


def test_duplicate_session_guard_detects_conflicts() -> None:
    from cesso.lichess.guard import DuplicateBotSessionError, check_no_duplicate_session

    # 1. Local process conflict
    with pytest.raises(DuplicateBotSessionError, match="process"):
        check_no_duplicate_session(
            local_processes=["1234 python3 lichess-bot.py"],
            docker_containers=[],
            hetzner_servers=[],
            active_lichess_games=[],
        )

    # 2. Docker container conflict
    with pytest.raises(DuplicateBotSessionError, match="container"):
        check_no_duplicate_session(
            local_processes=[],
            docker_containers=["cesso-lichess-bot (Up 2 minutes)"],
            hetzner_servers=[],
            active_lichess_games=[],
        )

    # 3. Hetzner VM conflict
    with pytest.raises(DuplicateBotSessionError, match="Hetzner"):
        check_no_duplicate_session(
            local_processes=[],
            docker_containers=[],
            hetzner_servers=[{"name": "cesso-lichess-1", "status": "running"}],
            active_lichess_games=[],
        )

    # 4. Active Lichess game conflict
    with pytest.raises(DuplicateBotSessionError, match="active Lichess"):
        check_no_duplicate_session(
            local_processes=[],
            docker_containers=[],
            hetzner_servers=[],
            active_lichess_games=["game123"],
        )

    # 5. Clean environment passes
    check_no_duplicate_session(
        local_processes=[],
        docker_containers=[],
        hetzner_servers=[],
        active_lichess_games=[],
    )


@pytest.mark.parametrize(
    ("rating", "base", "increment", "accepted"),
    [
        (2200, 180, 2, True),
        (2600, 300, 3, True),
        (2199, 180, 2, False),
        (2601, 300, 3, False),
        (2400, 180, 3, False),
        (2400, 300, 2, False),
        (2400, 240, 2, False),
        (2400, None, None, False),
        (None, 180, 2, False),
    ],
)
def test_incoming_challenge_policy(monkeypatch, rating, base, increment, accepted) -> None:
    from types import SimpleNamespace

    from cesso.lichess.extra_game_handlers import is_supported_extra

    monkeypatch.delenv("CESSO_MIN_RATING", raising=False)
    monkeypatch.delenv("CESSO_MAX_RATING", raising=False)
    challenge = SimpleNamespace(
        challenger=SimpleNamespace(name="opponent", rating=rating), base=base, increment=increment,
    )
    assert is_supported_extra(challenge) is accepted


def test_matchmaking_uses_only_exact_clock_pairs_and_absolute_ratings(monkeypatch) -> None:
    from itertools import product

    from cesso.lichess.config import render_lichess_config

    monkeypatch.setenv("LICHESS_BOT_TOKEN", "lip_dummy_test_token")
    cfg = yaml.safe_load(render_lichess_config(matchmaking=True))
    matchmaking = cfg["matchmaking"]
    profiles = [matchmaking] + [matchmaking | override for override in matchmaking.get("overrides", {}).values()]
    clocks = set()
    for profile in profiles:
        clocks.update(product(profile["challenge_initial_time"], profile["challenge_increment"]))
        assert profile["challenge_mode"] == "rated"
        assert profile["opponent_min_rating"] == 2200
        assert profile["opponent_max_rating"] == 2600
        # Upstream replaces absolute bounds when this value is numeric, and its
        # config validator rejects explicit null. Omit it to preserve bounds.
        assert "opponent_rating_difference" not in profile
        assert not any(profile.get("challenge_days", []))
    assert clocks == {(180, 2), (300, 3)}


def test_runtime_policy_environment(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    from cesso.lichess.config import main
    from cesso.lichess.extra_game_handlers import game_specific_options, is_supported_extra

    monkeypatch.setenv("LICHESS_BOT_TOKEN", "lip_dummy_test_token")
    monkeypatch.setenv("CESSO_MIN_RATING", "2300")
    monkeypatch.setenv("CESSO_MAX_RATING", "2500")
    monkeypatch.setenv("CESSO_RATING_DIFF", "none")
    monkeypatch.setenv("CESSO_MATCHMAKING", "true")
    monkeypatch.setenv("CESSO_MATCHMAKING_MODE", "rated")
    output = tmp_path / "config.yml"
    monkeypatch.setattr("sys.argv", ["config", "--output", str(output)])
    assert main() == 0
    matchmaking = yaml.safe_load(output.read_text())["matchmaking"]
    assert matchmaking["allow_matchmaking"] is True
    assert matchmaking["challenge_mode"] == "rated"
    assert matchmaking["opponent_min_rating"] == 2300
    assert matchmaking["opponent_max_rating"] == 2500
    assert "opponent_rating_difference" not in matchmaking
    for rating, accepted in [(2299, False), (2300, True), (2500, True), (2501, False)]:
        challenge = SimpleNamespace(challenger=SimpleNamespace(name="opponent", rating=rating), base=180, increment=2)
        assert is_supported_extra(challenge) is accepted
    assert game_specific_options(SimpleNamespace()) == {}

@pytest.mark.parametrize(
    ("username", "base", "increment", "accepted"),
    [("mRbOtOm", 180, 2, True), ("MrBotom", 300, 3, True),
     ("someone_else", 180, 2, False), ("MrBotom", 180, 3, False)],
)
def test_rating_exception_keeps_clock_and_other_player_filters(monkeypatch, username, base, increment, accepted) -> None:
    from types import SimpleNamespace

    from cesso.lichess.extra_game_handlers import is_supported_extra

    monkeypatch.setenv("CESSO_RATING_EXEMPT_USERS", "MrBotom")
    challenge = SimpleNamespace(
        challenger=SimpleNamespace(name=username, rating=1500), base=base, increment=increment,
    )
    assert is_supported_extra(challenge) is accepted


def test_controller_env_and_cli_matchmaking_rating_bounds(monkeypatch) -> None:
    from cesso import cli
    from cesso.lichess.controller import _build_env_dict

    env_none = _build_env_dict(
        token="lip_dummy",
        profile="default",
        threads=1,
        hash_mb=128,
        move_overhead_ms=100,
        ponder=True,
        concurrency=1,
        matchmaking=True,
        challenge_mode="rated",
        min_rating=2200,
        max_rating=2600,
        rating_diff=None,
    )
    assert env_none["CESSO_RATING_DIFF"] == "none"

    env_num = _build_env_dict(
        token="lip_dummy",
        profile="default",
        threads=1,
        hash_mb=128,
        move_overhead_ms=100,
        ponder=True,
        concurrency=1,
        matchmaking=True,
        challenge_mode="rated",
        min_rating=2200,
        max_rating=2600,
        rating_diff=300,
    )
    assert env_num["CESSO_RATING_DIFF"] == "300"

    captured: list[dict] = []

    def fake_matchmaking(**kwargs):
        captured.append(kwargs)
        return {"ok": True}

    monkeypatch.setattr(cli, "lichess_matchmaking", fake_matchmaking)
    assert cli.main(["lichess", "matchmaking", "--enable", "--mode", "rated"]) == 0
    assert captured[-1]["enable"] is True
    assert captured[-1]["challenge_mode"] == "rated"
    assert captured[-1]["min_rating"] == 2200
    assert captured[-1]["max_rating"] == 2600
    assert captured[-1]["rating_diff"] is None

    assert cli.main(["lichess", "matchmaking", "--enable", "--rating-diff", "350"]) == 0
    assert captured[-1]["rating_diff"] == 350
    assert captured[-1]["challenge_mode"] is None

