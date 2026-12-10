const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const EXT_ROOT = path.resolve(__dirname, "../../chrome-extension");
const EXT_LIB = path.join(EXT_ROOT, "lib");

test("page_guard allows analysis/study pages and pauses live or ambiguous games", () => {
  const { classifyPage } = require(path.join(EXT_LIB, "page_guard.js"));

  assert.equal(classifyPage("https://www.chess.com/analysis").status, "active");
  assert.equal(classifyPage("https://www.chess.com/a/2xabc123").status, "active");
  assert.equal(classifyPage("https://www.chess.com/classroom/room1").status, "active");
  assert.equal(classifyPage("https://lichess.org/analysis").status, "active");
  assert.equal(classifyPage("https://lichess.org/study/abcd1234/efgh5678").status, "active");

  const onlinePlay = classifyPage("https://www.chess.com/play/online");
  assert.equal(onlinePlay.status, "paused");
  assert.match(onlinePlay.reason.toLowerCase(), /live|fair/);

  const lichessLive = classifyPage("https://lichess.org/aBcDeFgH");
  assert.equal(lichessLive.status, "paused");

  const ambiguousGame = classifyPage("https://www.chess.com/game/live/123456", {
    isFinishedConfirmed: false,
    hasActiveClock: false,
    hasActiveControls: false,
  });
  assert.equal(ambiguousGame.status, "paused");

  const activeClockGame = classifyPage("https://www.chess.com/game/live/123456", {
    isFinishedConfirmed: true,
    hasActiveClock: true,
    hasActiveControls: false,
  });
  assert.equal(activeClockGame.status, "paused");

  const activeControlsGame = classifyPage("https://www.chess.com/game/daily/999", {
    isFinishedConfirmed: true,
    hasActiveClock: false,
    hasActiveControls: true,
  });
  assert.equal(activeControlsGame.status, "paused");

  const finishedReview = classifyPage("https://www.chess.com/game/live/123456", {
    isFinishedConfirmed: true,
    hasActiveClock: false,
    hasActiveControls: false,
  });
  assert.equal(finishedReview.status, "active");
  assert.equal(finishedReview.site, "chesscom");
});

test("fen_builder builds accurate FEN with conservative castling rights", () => {
  const { buildFenFromPieces } = require(path.join(EXT_LIB, "fen_builder.js"));

  const startPieces = [
    { file: 0, rank: 0, piece: "R" },
    { file: 1, rank: 0, piece: "N" },
    { file: 2, rank: 0, piece: "B" },
    { file: 3, rank: 0, piece: "Q" },
    { file: 4, rank: 0, piece: "K" },
    { file: 5, rank: 0, piece: "B" },
    { file: 6, rank: 0, piece: "N" },
    { file: 7, rank: 0, piece: "R" },
    ...Array.from({ length: 8 }, (_, f) => ({ file: f, rank: 1, piece: "P" })),
    ...Array.from({ length: 8 }, (_, f) => ({ file: f, rank: 6, piece: "p" })),
    { file: 0, rank: 7, piece: "r" },
    { file: 1, rank: 7, piece: "n" },
    { file: 2, rank: 7, piece: "b" },
    { file: 3, rank: 7, piece: "q" },
    { file: 4, rank: 7, piece: "k" },
    { file: 5, rank: 7, piece: "b" },
    { file: 6, rank: 7, piece: "n" },
    { file: 7, rank: 7, piece: "r" },
  ];

  assert.equal(
    buildFenFromPieces(startPieces, "w"),
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
  );

  const endgamePieces = [
    { file: 6, rank: 0, piece: "K" },
    { file: 4, rank: 0, piece: "R" },
    { file: 6, rank: 7, piece: "k" },
  ];
  assert.equal(buildFenFromPieces(endgamePieces, "b"), "6k1/8/8/8/8/8/8/4R1K1 b - - 0 1");
});

test("arrow_geometry maps UCI moves accurately for white and black orientations", () => {
  const { computeArrowGeometry } = require(path.join(EXT_LIB, "arrow_geometry.js"));

  const whiteArrow = computeArrowGeometry("e2e4", "white", 800);
  assert.equal(whiteArrow.x1, 450);
  assert.equal(whiteArrow.y1, 650);
  assert.equal(whiteArrow.x2, 450);
  assert.equal(whiteArrow.y2, 450);

  const blackArrow = computeArrowGeometry("e2e4", "black", 800);
  assert.equal(blackArrow.x1, 350);
  assert.equal(blackArrow.y1, 150);
  assert.equal(blackArrow.x2, 350);
  assert.equal(blackArrow.y2, 350);

  const promoArrow = computeArrowGeometry("e7e8q", "white", 800);
  assert.equal(promoArrow.x2, 450);
  assert.equal(promoArrow.y2, 50);

  assert.equal(computeArrowGeometry("invalid", "white", 800), null);
});

test("eval_format formats White-perspective scores and eval bar percentages", () => {
  const { formatEvalScore, evalToWhitePercent } = require(path.join(EXT_LIB, "eval_format.js"));

  assert.equal(formatEvalScore(145, null), "+1.45");
  assert.equal(formatEvalScore(-82, null), "-0.82");
  assert.equal(formatEvalScore(0, null), "0.00");
  assert.equal(formatEvalScore(null, 3), "M3");
  assert.equal(formatEvalScore(null, -2), "-M2");

  assert.equal(evalToWhitePercent(0, null), 50);
  assert.ok(evalToWhitePercent(200, null) > 65);
  assert.ok(evalToWhitePercent(-200, null) < 35);
  assert.equal(evalToWhitePercent(null, 1), 100);
  assert.equal(evalToWhitePercent(null, -1), 0);
});

test("chesscom_adapter parses piece classes and square coordinates", () => {
  const { parseChessComPieceClasses } = require(path.join(EXT_LIB, "chesscom_adapter.js"));

  assert.deepEqual(parseChessComPieceClasses(["piece", "wp", "square-52"]), {
    file: 4,
    rank: 1,
    piece: "P",
  });
  assert.deepEqual(parseChessComPieceClasses(["piece", "bk", "square-58"]), {
    file: 4,
    rank: 7,
    piece: "k",
  });
  assert.equal(parseChessComPieceClasses(["piece", "dragging"]), null);
});

test("lichess_adapter parses translate transforms for white and black orientations", () => {
  const { parseLichessPieceTransform } = require(path.join(EXT_LIB, "lichess_adapter.js"));

  assert.deepEqual(
    parseLichessPieceTransform(["white", "pawn"], "translate(400px, 600px)", 800, "white"),
    { file: 4, rank: 1, piece: "P" }
  );
  assert.deepEqual(
    parseLichessPieceTransform(["white", "pawn"], "translate(300px, 100px)", 800, "black"),
    { file: 4, rank: 1, piece: "P" }
  );
  assert.deepEqual(
    parseLichessPieceTransform(["black", "king"], "translate(400%, 0%)", 800, "white"),
    { file: 4, rank: 7, piece: "k" }
  );
  assert.equal(
    parseLichessPieceTransform(["white", "queen", "ghost"], "translate(300px, 700px)", 800, "white"),
    null
  );
});

test("manifest.json is valid MV3 and references existing extension files", () => {
  const manifestPath = path.join(EXT_ROOT, "manifest.json");
  const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));

  assert.equal(manifest.manifest_version, 3);
  assert.ok(manifest.permissions.includes("sidePanel"));
  assert.ok(fs.existsSync(path.join(EXT_ROOT, manifest.background.service_worker)));
  assert.ok(fs.existsSync(path.join(EXT_ROOT, manifest.side_panel.default_path)));
  for (const cs of manifest.content_scripts) {
    for (const jsFile of cs.js) {
      assert.ok(fs.existsSync(path.join(EXT_ROOT, jsFile)), `Missing ${jsFile}`);
    }
  }
});

test("chesscom_adapter detectChessComLiveSignals fails safe on ambiguous pages", () => {
  const { detectChessComLiveSignals } = require(path.join(EXT_LIB, "chesscom_adapter.js"));

  function makeMockDoc(matchesMap, buttons = [], resultNodes = []) {
    return {
      querySelector(sel) {
        return matchesMap[sel] || null;
      },
      querySelectorAll(sel) {
        if (sel.includes("button")) return buttons;
        if (sel.includes("result-row")) return resultNodes;
        return [];
      },
    };
  }

  const ambiguousDaily = detectChessComLiveSignals(makeMockDoc({}));
  assert.equal(ambiguousDaily.isFinishedConfirmed, false);

  const activeClock = detectChessComLiveSignals(
    makeMockDoc({ ".clock-player-turn": {}, ".game-over-header-component": {} })
  );
  assert.equal(activeClock.hasActiveClock, true);
  assert.equal(activeClock.isFinishedConfirmed, false);

  const resignActive = detectChessComLiveSignals(
    makeMockDoc({ ".game-over-header-component": {} }, [
      { disabled: false, textContent: "Resign", getAttribute: () => "" },
    ])
  );
  assert.equal(resignActive.hasActiveControls, true);
  assert.equal(resignActive.isFinishedConfirmed, false);

  const finishedReview = detectChessComLiveSignals(
    makeMockDoc({ ".game-review-buttons-component": {} }, [], [{ textContent: "1-0 White won" }])
  );
  assert.equal(finishedReview.hasActiveClock, false);
  assert.equal(finishedReview.hasActiveControls, false);
  assert.equal(finishedReview.isFinishedConfirmed, true);
});


