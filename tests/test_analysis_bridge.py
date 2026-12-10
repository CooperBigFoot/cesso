import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import chess
import pytest


def test_analyzer_returns_top3_distinct_legal_moves_with_san_and_uci() -> None:
    from cesso.analysis.analyzer import VanguardAnalyzer

    analyzer = VanguardAnalyzer(hash_mb=16, threads=1)
    fen = chess.STARTING_FEN
    result = analyzer.analyze(fen, movetime_ms=250, multipv=3, stage="fast")

    assert result["profile"] == "vanguard-v2"
    assert result["turn"] == "w"
    assert result["game_over"] is False
    assert result["depth"] >= 1
    lines = result["lines"]
    assert len(lines) == 3

    board = chess.Board(fen)
    seen_uci: set[str] = set()
    for idx, line in enumerate(lines, start=1):
        assert line["rank"] == idx
        uci = line["uci"]
        assert uci not in seen_uci
        seen_uci.add(uci)
        move = chess.Move.from_uci(uci)
        assert move in board.legal_moves
        assert line["san"] == board.san(move)
        assert line["pv_uci"][0] == uci
        assert line["pv_san"][0] == line["san"]
        replay = board.copy()
        for pv_uci, pv_san in zip(line["pv_uci"], line["pv_san"], strict=True):
            mv = chess.Move.from_uci(pv_uci)
            assert mv in replay.legal_moves
            assert replay.san(mv) == pv_san
            replay.push(mv)


def test_analyzer_ranks_white_mate_in_1_first_with_positive_white_mate() -> None:
    from cesso.analysis.analyzer import VanguardAnalyzer

    analyzer = VanguardAnalyzer(hash_mb=16, threads=1)
    fen = "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1"
    result = analyzer.analyze(fen, depth=5, multipv=3)

    assert result["game_over"] is False
    assert result["mate_in"] == 1
    assert result["score_cp"] is None
    assert result["lines"][0]["rank"] == 1
    assert result["lines"][0]["uci"] == "e1e8"
    assert result["lines"][0]["san"] == "Re8#"
    assert result["lines"][0]["mate_in"] == 1


def test_analyzer_ranks_black_mate_in_1_first_with_negative_white_mate() -> None:
    from cesso.analysis.analyzer import VanguardAnalyzer

    analyzer = VanguardAnalyzer(hash_mb=16, threads=1)
    fen = "4r1k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1"
    result = analyzer.analyze(fen, depth=5, multipv=3)

    assert result["game_over"] is False
    assert result["turn"] == "b"
    assert result["mate_in"] == -1
    assert result["score_cp"] is None
    assert result["lines"][0]["rank"] == 1
    assert result["lines"][0]["uci"] == "e8e1"
    assert result["lines"][0]["san"] == "Re1#"
    assert result["lines"][0]["mate_in"] == -1


def test_analyzer_handles_fewer_than_3_legal_moves_and_game_over() -> None:
    from cesso.analysis.analyzer import VanguardAnalyzer

    analyzer = VanguardAnalyzer(hash_mb=16, threads=1)

    two_move_fen = "7k/8/8/8/8/5q2/8/7K w - - 0 1"
    two_res = analyzer.analyze(two_move_fen, depth=4, multipv=3)
    assert two_res["game_over"] is False
    assert len(two_res["lines"]) == 2
    assert {line["uci"] for line in two_res["lines"]} == {"h1g1", "h1h2"}

    mate_board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1")
    mate_board.push_uci("e1e8")
    mate_res = analyzer.analyze(mate_board.fen(), depth=4, multipv=3)
    assert mate_res["game_over"] is True
    assert mate_res["game_over_reason"] == "checkmate"
    assert mate_res["lines"] == []

    stalemate_fen = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"
    stale_res = analyzer.analyze(stalemate_fen, depth=4, multipv=3)
    assert stale_res["game_over"] is True
    assert stale_res["game_over_reason"] == "stalemate"
    assert stale_res["lines"] == []
    assert stale_res["score_cp"] == 0
    assert stale_res["mate_in"] is None


def test_analyzer_rejects_invalid_fen() -> None:
    from cesso.analysis.analyzer import VanguardAnalyzer

    analyzer = VanguardAnalyzer(hash_mb=16, threads=1)
    with pytest.raises(ValueError):
        analyzer.analyze("not-a-valid-fen")


def test_child_score_and_mate_conversion_to_white_perspective() -> None:
    from cesso.analysis.analyzer import _child_to_root_stm, _stm_to_white

    assert _child_to_root_stm(120, None) == (-120, None)
    assert _child_to_root_stm(-85, None) == (85, None)
    assert _child_to_root_stm(None, 1) == (None, -1)
    assert _child_to_root_stm(None, -1) == (None, 2)
    assert _child_to_root_stm(None, -2) == (None, 3)

    assert _stm_to_white(chess.WHITE, 145, None) == (145, None)
    assert _stm_to_white(chess.BLACK, 145, None) == (-145, None)
    assert _stm_to_white(chess.WHITE, None, 2) == (None, 2)
    assert _stm_to_white(chess.BLACK, None, 2) == (None, -2)


def test_analysis_http_server_health_cors_analyze_and_errors() -> None:
    from cesso.analysis.server import AnalysisServer

    server = AnalysisServer(host="127.0.0.1", port=0, hash_mb=16, threads=1)
    server.start_in_thread()
    try:
        base = f"http://127.0.0.1:{server.port}"

        with urllib.request.urlopen(f"{base}/api/health", timeout=3) as resp:
            assert resp.status == 200
            assert resp.headers.get("Access-Control-Allow-Origin") == "*"
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["engine"] == "vanguard"
            assert health["profile"] == "vanguard-v2"

        opt_req = urllib.request.Request(f"{base}/api/analyze", method="OPTIONS")
        with urllib.request.urlopen(opt_req, timeout=3) as resp:
            assert resp.status == 204
            assert resp.headers.get("Access-Control-Allow-Origin") == "*"
            assert "POST" in (resp.headers.get("Access-Control-Allow-Methods") or "")

        analyze_req = urllib.request.Request(
            f"{base}/api/analyze",
            data=json.dumps(
                {
                    "fen": "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",
                    "depth": 5,
                    "multipv": 3,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(analyze_req, timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Access-Control-Allow-Origin") == "*"
            body = json.loads(resp.read().decode("utf-8"))
            assert body["profile"] == "vanguard-v2"
            assert body["mate_in"] == 1
            assert body["lines"][0]["uci"] == "e1e8"
            assert body["lines"][0]["san"] == "Re8#"

        bad_fen_req = urllib.request.Request(
            f"{base}/api/analyze",
            data=json.dumps({"fen": "invalid-fen"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_fen_req, timeout=3)
        assert exc_info.value.code == 400
        assert exc_info.value.headers.get("Access-Control-Allow-Origin") == "*"

        bad_json_req = urllib.request.Request(
            f"{base}/api/analyze",
            data=b"{not json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info2:
            urllib.request.urlopen(bad_json_req, timeout=3)
        assert exc_info2.value.code == 400
    finally:
        server.shutdown()


def test_cli_exposes_analyze_subcommand(capsys) -> None:
    from cesso.cli import main

    with pytest.raises(SystemExit) as exc_info:
        main(["analyze", "--help"])
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "--port" in out
    assert "--host" in out


def test_analysis_server_cancels_stale_request_when_newer_arrives() -> None:
    from cesso.analysis.server import AnalysisServer

    server = AnalysisServer(host="127.0.0.1", port=0, hash_mb=16, threads=1)
    server.start_in_thread()
    try:
        base = f"http://127.0.0.1:{server.port}"
        first_result: dict[str, object] = {}

        def _send_first() -> None:
            req = urllib.request.Request(
                f"{base}/api/analyze",
                data=json.dumps({"fen": chess.STARTING_FEN, "movetime_ms": 5000, "multipv": 3}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                first_result["body"] = json.loads(resp.read().decode("utf-8"))

        thread = threading.Thread(target=_send_first)
        thread.start()
        time.sleep(0.12)

        second_req = urllib.request.Request(
            f"{base}/api/analyze",
            data=json.dumps(
                {
                    "fen": "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",
                    "depth": 4,
                    "multipv": 3,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(second_req, timeout=5) as resp:
            assert resp.status == 200
            second_body = json.loads(resp.read().decode("utf-8"))
        elapsed = time.perf_counter() - t0
        thread.join(timeout=3)

        assert elapsed < 1.0
        assert second_body["cancelled"] is False
        assert second_body["lines"][0]["uci"] == "e1e8"
        assert isinstance(first_result.get("body"), dict)
        assert first_result["body"]["cancelled"] is True
    finally:
        server.shutdown()


def test_analysis_module_has_zero_catfish_or_ml_imports() -> None:
    analysis_dir = Path(__file__).resolve().parents[1] / "src" / "cesso" / "analysis"
    forbidden = ("catfish", "torch", "onnx", "tensorflow", "nnue")
    for py_file in analysis_dir.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8").lower()
        for word in forbidden:
            assert word not in content, f"Forbidden reference '{word}' in {py_file}"



