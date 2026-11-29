from pathlib import Path

import pytest
import yaml


def test_catfish_token_and_config_isolation(tmp_path, monkeypatch) -> None:
    from cesso.lichess.config import render_lichess_config, resolve_lichess_token

    monkeypatch.setenv("LICHESS_BOT_TOKEN", "lip_vanguard_token_123456")
    monkeypatch.setenv("CATFISH_LICHESS_BOT_TOKEN", "lip_catfish_token_abcdef")

    assert resolve_lichess_token(env_file=tmp_path / "missing.env", search_git_common_dir=False) == "lip_vanguard_token_123456"
    assert (
        resolve_lichess_token(
            env_file=tmp_path / "missing.env",
            search_git_common_dir=False,
            env_var="CATFISH_LICHESS_BOT_TOKEN",
        )
        == "lip_catfish_token_abcdef"
    )

    repo_root = Path(__file__).resolve().parents[1]
    cfg_text = render_lichess_config(
        template_path=repo_root / "config" / "catfish-lichess-bot.yml.template",
        token_env_var="CATFISH_LICHESS_BOT_TOKEN",
        engine_name="catfish-uci",
        include_eval_profile=False,
        extra_uci_options={"CatfishRisk": "chaos_gambler"},
        threads=2,
        hash_mb=256,
    )
    cfg = yaml.safe_load(cfg_text)
    assert cfg["token"] == "lip_catfish_token_abcdef"
    assert cfg["engine"]["name"] == "catfish-uci"
    assert "EvalProfile" not in cfg["engine"]["uci_options"]
    assert cfg["engine"]["uci_options"]["CatfishRisk"] == "chaos_gambler"
    assert cfg["engine"]["uci_options"]["Threads"] == 2
    assert cfg["engine"]["uci_options"]["Hash"] == 256


def test_catfish_guard_allows_coexisting_vanguard_container() -> None:
    from cesso.lichess.guard import DuplicateBotSessionError, check_no_duplicate_session

    # Running cesso-lichess-bot does NOT block catfish-lichess-bot
    check_no_duplicate_session(
        local_processes=[],
        docker_containers=["cesso-lichess-bot (Up 3 hours)"],
        hetzner_servers=[],
        active_lichess_games=[],
        container_name="catfish-lichess-bot",
    )

    # Running catfish-lichess-bot DOES block a second catfish-lichess-bot
    with pytest.raises(DuplicateBotSessionError, match="container"):
        check_no_duplicate_session(
            local_processes=[],
            docker_containers=["cesso-lichess-bot (Up 3 hours)", "catfish-lichess-bot (Up 1 minute)"],
            hetzner_servers=[],
            active_lichess_games=[],
            container_name="catfish-lichess-bot",
        )


def test_catfish_cli_lichess_namespace_and_docker_files(monkeypatch) -> None:
    from catfish import cli
    from cesso.lichess import controller

    captured: list[dict] = []

    def fake_up(**kwargs):
        captured.append(kwargs)
        return {"ok": True}

    monkeypatch.setattr(controller, "lichess_up", fake_up)
    assert cli.main(["lichess", "up", "--target", "local"]) == 0
    assert captured[-1]["profile"] == "chaos_gambler"
    assert cli.main(["lichess", "up", "--target", "local", "--risk", "disciplined_predator"]) == 0
    assert captured[-1]["token_env_var"] == "CATFISH_LICHESS_BOT_TOKEN"
    assert captured[-1]["container_name"] == "catfish-lichess-bot"
    assert captured[-1]["dockerfile"] == "Dockerfile.catfish"
    assert captured[-1]["engine_name"] == "catfish-uci"
    assert captured[-1]["include_eval_profile"] is False

    repo_root = Path(__file__).resolve().parents[1]
    df = (repo_root / "Dockerfile.catfish").read_text(encoding="utf-8")
    assert "catfish" in df
    assert "torch" not in df.lower()
    dc = (repo_root / "docker-compose.catfish.yml").read_text(encoding="utf-8")
    assert "CATFISH_LICHESS_BOT_TOKEN" in dc
    assert "catfish-lichess-bot" in dc
