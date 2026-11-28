import json
import time
import urllib.request

SAMPLE_LOG = """
Score of cesso-vanguard vs cesso-classic: 28 - 18 - 14 [0.583] 60
--------------------------------------------------
Results of cesso-vanguard vs cesso-classic (5+0.05, 1t, 32MB, benchmark_suite.epd):
Elo: 58.50 +/- 65.10, nElo: 82.40 +/- 90.00
LOS: 96.10 %, DrawRatio: 23.33 %, PairsRatio: 1.80
Games: 60, Wins: 28, Losses: 18, Draws: 14, Points: 35.0 (58.33 %)
Ptnml(0-2): [2, 5, 10, 8, 5], WL/DD Ratio: 2.00
--------------------------------------------------
Finished match
Total Time: 00:02:10 (hours:minutes:seconds)
"""

SAMPLE_PGN = """[Event "Fastchess Tournament"]
[Site "?"]
[Date "2026.11.28"]
[Round "1"]
[White "cesso-vanguard"]
[Black "cesso-classic"]
[Result "1-0"]
[SetUp "1"]
[FEN "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"]
[TimeControl "5+0.05"]
[ECO "C50"]
[Opening "Italian Game"]

1. e4 {+0.25/12 0.120s} e5 {-0.20/11 0.110s} 2. Nf3 {+0.30/12 0.130s}
Nc6 {-0.28/12 0.140s} 3. Bc4 {+0.35/13 0.150s} 1-0
"""


def test_parse_fastchess_log_and_pgn_timelines() -> None:
    from cesso.viewer.parser import parse_fastchess_log, parse_pgn_games

    stats = parse_fastchess_log(SAMPLE_LOG)
    assert stats["elo"] == 58.50
    assert stats["elo_error"] == 65.10
    assert stats["los"] == 96.10
    assert stats["draw_ratio"] == 23.33
    assert stats["games"] == 60
    assert stats["wins"] == 28
    assert stats["losses"] == 18
    assert stats["draws"] == 14
    assert stats["score_pct"] == 58.33
    assert stats["ptnml"] == [2, 5, 10, 8, 5]

    games = parse_pgn_games(SAMPLE_PGN)
    assert len(games) == 1
    g = games[0]
    assert g["white"] == "cesso-vanguard"
    assert g["black"] == "cesso-classic"
    assert g["result"] == "1-0"
    assert g["opening"] == "Italian Game"
    assert len(g["moves"]) == 5

    m0 = g["moves"][0]
    assert m0["san"] == "e4"
    assert m0["uci"] == "e2e4"
    assert m0["eval_cp"] == 25
    assert m0["depth"] == 12
    assert m0["move_time_s"] == 0.120
    # After 1. e4 with 5+0.05: 5.0 - 0.12 + 0.05 = 4.93s
    assert abs(m0["wtime_s"] - 4.93) < 1e-6


def test_viewer_http_endpoints_and_live_arena(tmp_path) -> None:
    from cesso.viewer.server import ViewerServer

    bench_dir = tmp_path / "benchmarks" / "20261128-000001"
    bench_dir.mkdir(parents=True)
    (bench_dir / "ab_vanguard_vs_classic.log").write_text(SAMPLE_LOG, encoding="utf-8")
    (bench_dir / "ab_vanguard_vs_classic.pgn").write_text(SAMPLE_PGN, encoding="utf-8")
    (bench_dir / "nps_bench.txt").write_text("bench profile=vanguard threads=1 depth=9 nodes=1000 time_s=0.01 nps=100000\n")
    (bench_dir / "summary.json").write_text(json.dumps({"run_id": "20261128-000001", "tc": "5+0.05"}))

    srv = ViewerServer(benchmarks_dir=tmp_path / "benchmarks", host="127.0.0.1", port=0)
    srv.start_in_thread()
    try:
        base = f"http://127.0.0.1:{srv.port}"
        with urllib.request.urlopen(f"{base}/", timeout=3) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "cesso" in html.lower()

        with urllib.request.urlopen(f"{base}/api/tournaments", timeout=3) as resp:
            runs = json.loads(resp.read().decode("utf-8"))
            assert runs["runs"][0]["run_id"] == "20261128-000001"

        with urllib.request.urlopen(f"{base}/api/tournaments/20261128-000001", timeout=3) as resp:
            detail = json.loads(resp.read().decode("utf-8"))
            assert len(detail["matches"]) == 1
            assert detail["matches"][0]["stats"]["wins"] == 28

        # Start an isolated live arena match and confirm moves/eval/PV/clocks appear
        req = urllib.request.Request(
            f"{base}/api/live/start",
            data=json.dumps(
                {
                    "white_profile": "vanguard",
                    "black_profile": "classic",
                    "base_seconds": 3.0,
                    "inc_seconds": 0.05,
                    "rounds": 1,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            assert resp.status == 200

        deadline = time.monotonic() + 6.0
        saw_move = False
        while time.monotonic() < deadline:
            with urllib.request.urlopen(f"{base}/api/live/status", timeout=3) as resp:
                st = json.loads(resp.read().decode("utf-8"))
            if st["moves"] and st["thinking"].get("pv_san") and st["thinking"].get("pv_uci"):
                assert st["thinking"]["depth"] >= 1
                assert "wtime_s" in st and "btime_s" in st
                saw_move = True
                break
            time.sleep(0.1)
        assert saw_move is True

        stop_req = urllib.request.Request(f"{base}/api/live/stop", data=b"{}", method="POST")
        with urllib.request.urlopen(stop_req, timeout=3) as resp:
            assert resp.status == 200
    finally:
        srv.shutdown()


def test_parse_fastchess_log_uses_final_summary_block() -> None:
    from cesso.viewer.parser import parse_fastchess_log

    intermediate_only = """
Started game 19 of 60 (cesso-vanguard vs cesso-storm)
--------------------------------------------------
Results of cesso-vanguard vs cesso-storm (5+0.05, 1t, 32MB, benchmark_suite.epd):
Elo: -15.00 +/- 70.00, nElo: -20.00 +/- 90.00
LOS: 35.00 %, DrawRatio: 30.00 %, PairsRatio: 0.90
Games: 20, Wins: 6, Losses: 7, Draws: 7, Points: 9.5 (47.50 %)
Ptnml(0-2): [1, 3, 3, 2, 1], WL/DD Ratio: 1.00
--------------------------------------------------
"""
    mid = parse_fastchess_log(intermediate_only)
    assert mid["games"] == 20
    assert mid["elo"] == -15.00
    assert mid["finished"] is False

    multi_block = (
        intermediate_only
        + """
Finished game 60 of 60 (cesso-storm vs cesso-vanguard): 1/2-1/2 {Draw}
--------------------------------------------------
Results of cesso-vanguard vs cesso-storm (5+0.05, 1t, 32MB, benchmark_suite.epd):
Elo: 34.86 +/- 62.20, nElo: 50.15 +/- 87.91
LOS: 86.82 %, DrawRatio: 40.00 %, PairsRatio: 1.25
Games: 60, Wins: 22, Losses: 16, Draws: 22, Points: 33.0 (55.00 %)
Ptnml(0-2): [0, 8, 12, 6, 4], WL/DD Ratio: 2.00
--------------------------------------------------
Finished match
Total Time: 00:04:31 (hours:minutes:seconds)
"""
    )
    final = parse_fastchess_log(multi_block)
    assert final["games"] == 60
    assert final["wins"] == 22
    assert final["losses"] == 16
    assert final["draws"] == 22
    assert final["elo"] == 34.86
    assert final["elo_error"] == 62.20
    assert final["nelo"] == 50.15
    assert final["los"] == 86.82
    assert final["draw_ratio"] == 40.00
    assert final["ptnml"] == [0, 8, 12, 6, 4]
    assert final["total_time"] == "00:04:31"
    assert final["finished"] is True
