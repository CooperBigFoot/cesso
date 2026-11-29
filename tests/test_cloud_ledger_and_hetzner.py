import pytest


def test_started_hour_billing_math_and_role_separation(tmp_path) -> None:
    from cesso.cloud.ledger import BudgetLedger

    ledger_path = tmp_path / "budget_ledger.jsonl"
    ledger = BudgetLedger(ledger_path, benchmark_cap_usd=3.0)

    # 120 seconds -> 1 started hour at €0.0147/hr (~$0.0162 at 1.10 FX)
    e1 = ledger.record_session(
        server_name="cesso-bench-1",
        role="benchmark",
        server_type="cx33",
        location="hel1",
        duration_seconds=120,
        hourly_eur=0.0147,
        eur_to_usd=1.10,
    )
    assert e1["started_hours"] == 1
    assert e1["estimated_usd"] == pytest.approx(0.0147 * 1.10, rel=1e-4)

    # 3601 seconds -> 2 started hours
    e2 = ledger.record_session(
        server_name="cesso-bench-2",
        role="benchmark",
        server_type="cx33",
        location="hel1",
        duration_seconds=3601,
        hourly_eur=0.0147,
        eur_to_usd=1.10,
    )
    assert e2["started_hours"] == 2

    # Live lichess hosting tracked separately and must NOT eat benchmark budget
    ledger.record_session(
        server_name="cesso-lichess-1",
        role="lichess",
        server_type="cx23",
        location="hel1",
        duration_seconds=36000,
        hourly_eur=0.00951,
        eur_to_usd=1.10,
    )

    summary = ledger.summary()
    assert summary["benchmark_usd"] == pytest.approx(3 * 0.0147 * 1.10, rel=1e-4)
    assert summary["lichess_usd"] == pytest.approx(10 * 0.00951 * 1.10, rel=1e-4)
    assert summary["benchmark_remaining_usd"] == pytest.approx(3.0 - summary["benchmark_usd"], rel=1e-4)

    # Cap enforcement
    with pytest.raises(RuntimeError, match="budget"):
        ledger.assert_budget_available(required_usd=3.0)


def test_hetzner_dynamic_fallback_and_guaranteed_teardown(monkeypatch, tmp_path) -> None:
    from cesso.cloud.hetzner import HetznerClient, ServerSpec
    from cesso.cloud.ledger import BudgetLedger

    calls: list[list[str]] = []
    deleted: list[str] = []

    def fake_run_hcloud(args: list[str], check: bool = True):
        calls.append(args)
        if args[:2] == ["server-type", "list"]:
            return 0, '[{"name":"cx33","cores":4,"memory":8,"disk":80,"architecture":"x86","deprecated":false,"prices":[{"location":"hel1","price_hourly":{"gross":"0.0147"}},{"location":"fsn1","price_hourly":{"gross":"0.0147"}}]},{"name":"cx23","cores":2,"memory":4,"disk":40,"architecture":"x86","deprecated":false,"prices":[{"location":"hel1","price_hourly":{"gross":"0.00951"}}]}]', ""
        if args[:2] == ["location", "list"]:
            return 0, '[{"name":"hel1"},{"name":"fsn1"}]', ""
        if args[:2] == ["server", "create"]:
            # First candidate cx33@hel1 fails with resource_unavailable; fallback cx33@fsn1 succeeds
            stype = args[args.index("--type") + 1]
            loc = args[args.index("--location") + 1]
            if stype == "cx33" and loc == "hel1":
                return 1, "", "hcloud: server type cx33 in hel1 resource_unavailable"
            return 0, '{"server":{"id":999,"name":"cesso-bench-test","public_net":{"ipv4":{"ip":"1.2.3.4"}}}}', ""
        if args[:2] == ["server", "delete"]:
            deleted.append(args[2])
            return 0, "", ""
        if args[:2] == ["server", "list"]:
            return 0, "[]", ""
        return 0, "{}", ""

    client = HetznerClient(context="pourpoint", ssh_key="nicolas-workstation", runner=fake_run_hcloud)
    ledger = BudgetLedger(tmp_path / "ledger.jsonl")

    spec = ServerSpec(
        name="cesso-bench-test",
        role="benchmark",
        candidates=[("cx33", "hel1"), ("cx33", "fsn1"), ("cx23", "hel1")],
    )

    with pytest.raises(RuntimeError, match="boom"):
        with client.ephemeral_server(spec, ledger=ledger) as srv:
            assert srv.ip == "1.2.3.4"
            assert srv.server_type == "cx33"
            assert srv.location == "fsn1"
            raise RuntimeError("boom")

    assert deleted == ["cesso-bench-test"]
    assert ledger.summary()["benchmark_sessions"] == 1


def test_git_ref_tarball_pgn_identity_and_matched_engine_opts(tmp_path) -> None:
    from cesso.cloud.benchmark import (
        REPO_ROOT,
        _create_git_ref_tarball,
        _format_cesso_engine_opts,
        _format_stockfish_engine_opts,
        verify_pgn_identities,
    )

    tar_path = tmp_path / "head.tar.gz"
    sha = _create_git_ref_tarball(REPO_ROOT, "HEAD", tar_path)
    assert len(sha) == 40
    assert tar_path.exists() and tar_path.stat().st_size > 0

    c_opts = _format_cesso_engine_opts(
        "/root/tools/cesso-uci.sh", "cesso-vanguard-v2", "vanguard-v2", hash_mb=32, threads=1
    )
    assert "name=cesso-vanguard-v2" in c_opts
    assert "option.Hash=32" in c_opts
    assert "option.Threads=1" in c_opts
    assert "option.EvalProfile=vanguard-v2" in c_opts

    sf_opts = _format_stockfish_engine_opts("/usr/games/stockfish", 2800, hash_mb=32, threads=1)
    assert "name=sf-2800" in sf_opts
    assert "option.Hash=32" in sf_opts
    assert "option.Threads=1" in sf_opts
    assert "option.UCI_LimitStrength=true" in sf_opts
    assert "option.UCI_Elo=2800" in sf_opts

    sample_pgn = (
        '[White "cesso-vanguard-v2"]\n[Black "sf-2800"]\n\n1. e4 e5 *\n\n'
        '[White "sf-2800"]\n[Black "cesso-vanguard-v2"]\n\n1. d4 d5 *\n'
    )
    chk = verify_pgn_identities(sample_pgn, {"cesso-vanguard-v2", "sf-2800"})
    assert chk["ok"] is True
    assert chk["games"] == 2
    assert chk["white_counts"] == {"cesso-vanguard-v2": 1, "sf-2800": 1}
    assert chk["black_counts"] == {"sf-2800": 1, "cesso-vanguard-v2": 1}

    bad_pgn = '[White "cesso-other"]\n[Black "sf-2800"]\n\n1. e4 e5 *\n'
    bad_chk = verify_pgn_identities(bad_pgn, {"cesso-vanguard-v2", "sf-2800"})
    assert bad_chk["ok"] is False
