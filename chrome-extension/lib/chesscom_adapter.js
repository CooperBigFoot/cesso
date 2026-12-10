(function (root) {
  const PIECE_MAP = {
    wp: "P",
    wn: "N",
    wb: "B",
    wr: "R",
    wq: "Q",
    wk: "K",
    bp: "p",
    bn: "n",
    bb: "b",
    br: "r",
    bq: "q",
    bk: "k",
  };

  function parseChessComPieceClasses(classList) {
    let piece = null;
    let file = null;
    let rank = null;

    for (const cls of classList || []) {
      if (cls === "dragging") {
        return null;
      }
      if (Object.prototype.hasOwnProperty.call(PIECE_MAP, cls)) {
        piece = PIECE_MAP[cls];
      } else if (/^square-[1-8][1-8]$/.test(cls)) {
        file = Number(cls[7]) - 1;
        rank = Number(cls[8]) - 1;
      }
    }

    if (!piece || file === null || rank === null) {
      return null;
    }
    return { file, rank, piece };
  }

  function findChessComBoard(doc) {
    return (
      doc.querySelector("wc-chess-board") ||
      doc.querySelector("chess-board") ||
      doc.querySelector(".board")
    );
  }

  function detectChessComLiveSignals(doc) {
    const activeClockSelectors = [
      ".clock-player-turn",
      ".clock-running",
      "[class*='clock-player-turn']",
      "[class*='clock-running']",
    ];
    const hasActiveClock = activeClockSelectors.some((sel) => Boolean(doc.querySelector(sel)));

    const controlButtons = Array.from(doc.querySelectorAll("button, [role='button']"));
    const hasActiveControls = controlButtons.some((btn) => {
      if (btn.disabled) return false;
      const text = (btn.textContent || "").trim().toLowerCase();
      const label = (btn.getAttribute("aria-label") || "").trim().toLowerCase();
      const combined = `${text} ${label}`;
      return /\b(resign|offer draw|abort)\b/.test(combined);
    });

    const finishedSelectors = [
      ".game-over-modal-content",
      ".game-over-header-component",
      ".game-result-component",
      ".result-row",
      ".game-review-buttons-component",
      "[data-cy='game-over-modal']",
      "[class*='game-over-header']",
      "[class*='game-review']",
    ];
    const hasFinishedElement = finishedSelectors.some((sel) => Boolean(doc.querySelector(sel)));

    const moveListResult = Array.from(
      doc.querySelectorAll(".result-row, .move-list-result, .game-over-message, [class*='result']")
    ).some((el) => /(1-0|0-1|1\/2-1\/2|won|drawn|checkmate|stalemate|resignation|timeout)/i.test(el.textContent || ""));

    return {
      hasActiveClock,
      hasActiveControls,
      isFinishedConfirmed: (hasFinishedElement || moveListResult) && !hasActiveClock && !hasActiveControls,
    };
  }

  function inferChessComTurn(doc, pieces) {
    const selectedNode = doc.querySelector(
      ".selected[data-ply], .node.selected, [class*='node'][class*='selected']"
    );
    if (selectedNode) {
      const plyAttr = selectedNode.getAttribute("data-ply");
      if (plyAttr && /^\d+$/.test(plyAttr)) {
        return { turn: Number(plyAttr) % 2 === 1 ? "b" : "w", turnInferred: true };
      }
      if (selectedNode.classList.contains("white-move") || selectedNode.classList.contains("white")) {
        return { turn: "b", turnInferred: true };
      }
      if (selectedNode.classList.contains("black-move") || selectedNode.classList.contains("black")) {
        return { turn: "w", turnInferred: true };
      }
    }

    const highlights = Array.from(doc.querySelectorAll(".highlight"));
    const pieceBySquare = new Map();
    for (const p of pieces) {
      pieceBySquare.set(`${p.file + 1}${p.rank + 1}`, p.piece);
    }
    for (const hl of highlights) {
      for (const cls of hl.classList) {
        const match = /^square-([1-8][1-8])$/.exec(cls);
        if (match && pieceBySquare.has(match[1])) {
          const movedPiece = pieceBySquare.get(match[1]);
          const wasWhite = movedPiece === movedPiece.toUpperCase();
          return { turn: wasWhite ? "b" : "w", turnInferred: true };
        }
      }
    }

    return { turn: "w", turnInferred: false };
  }

  function readChessComBoard(doc, fenBuilder) {
    const board = findChessComBoard(doc);
    if (!board) return null;

    const orientation = board.classList.contains("flipped") ? "black" : "white";
    const pieceNodes = board.querySelectorAll(".piece");
    const pieces = [];
    for (const node of pieceNodes) {
      const parsed = parseChessComPieceClasses(Array.from(node.classList));
      if (parsed) {
        pieces.push(parsed);
      }
    }
    if (pieces.length === 0) return null;

    const turnInfo = inferChessComTurn(doc, pieces);
    const fen = fenBuilder.buildFenFromPieces(pieces, turnInfo.turn);
    return {
      boardElement: board,
      orientation,
      fen,
      turn: turnInfo.turn,
      turnInferred: turnInfo.turnInferred,
    };
  }

  const api = {
    parseChessComPieceClasses,
    findChessComBoard,
    detectChessComLiveSignals,
    readChessComBoard,
  };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.VanguardLib = Object.assign(root.VanguardLib || {}, api);
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
