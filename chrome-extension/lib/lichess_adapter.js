(function (root) {
  const ROLE_MAP = {
    pawn: "p",
    knight: "n",
    bishop: "b",
    rook: "r",
    queen: "q",
    king: "k",
  };

  function parseLichessPieceTransform(classList, transformStr, boardSize, orientation) {
    let color = null;
    let role = null;
    for (const cls of classList || []) {
      if (cls === "ghost" || cls === "dragging") {
        return null;
      }
      if (cls === "white" || cls === "black") {
        color = cls;
      } else if (Object.prototype.hasOwnProperty.call(ROLE_MAP, cls)) {
        role = ROLE_MAP[cls];
      }
    }
    if (!color || !role || typeof transformStr !== "string") {
      return null;
    }

    const match = /translate(?:3d)?\(\s*([-0-9.]+)(px|%)\s*,\s*([-0-9.]+)(px|%)/.exec(transformStr);
    if (!match) {
      return null;
    }

    const xVal = Number(match[1]);
    const xUnit = match[2];
    const yVal = Number(match[3]);
    const yUnit = match[4];

    let col;
    let row;
    if (xUnit === "%" && yUnit === "%") {
      col = Math.round(xVal / 100);
      row = Math.round(yVal / 100);
    } else if (boardSize > 0) {
      const squareSize = boardSize / 8;
      col = Math.round(xVal / squareSize);
      row = Math.round(yVal / squareSize);
    } else {
      return null;
    }

    if (col < 0 || col > 7 || row < 0 || row > 7) {
      return null;
    }

    const file = orientation === "black" ? 7 - col : col;
    const rank = orientation === "black" ? row : 7 - row;
    const piece = color === "white" ? role.toUpperCase() : role;
    return { file, rank, piece };
  }

  function findLichessBoard(doc) {
    return doc.querySelector("cg-board");
  }

  function inferLichessFenFromInputs(doc) {
    const inputs = Array.from(doc.querySelectorAll("input.copyable, input[value*='/']"));
    for (const input of inputs) {
      const val = (input.value || "").trim();
      if (/^([prnbqkPRNBQK1-8]+\/){7}[prnbqkPRNBQK1-8]+\s+[wb]\s+[KQkq-]+\s+([a-h][36]|-)\s+\d+\s+\d+$/.test(val)) {
        return val;
      }
    }
    return null;
  }

  function inferLichessTurn(doc, pieces, boardSize, orientation) {
    const activeMove = doc.querySelector("kwdb.a1t, move.active, .tview2 .active");
    if (activeMove) {
      const prevSibling = activeMove.previousElementSibling;
      if (prevSibling && prevSibling.tagName.toLowerCase() === "index") {
        return { turn: "b", turnInferred: true };
      }
      if (prevSibling && prevSibling.tagName.toLowerCase() === "kwdb") {
        return { turn: "w", turnInferred: true };
      }
    }

    const lastMoves = Array.from(doc.querySelectorAll("cg-board square.last-move"));
    const pieceByCoord = new Map();
    for (const p of pieces) {
      pieceByCoord.set(`${p.file},${p.rank}`, p.piece);
    }
    for (const sq of lastMoves) {
      const parsed = parseLichessPieceTransform(
        ["white", "pawn"],
        sq.style ? sq.style.transform : "",
        boardSize,
        orientation
      );
      if (parsed && pieceByCoord.has(`${parsed.file},${parsed.rank}`)) {
        const piece = pieceByCoord.get(`${parsed.file},${parsed.rank}`);
        return { turn: piece === piece.toUpperCase() ? "b" : "w", turnInferred: true };
      }
    }

    return { turn: "w", turnInferred: false };
  }

  function readLichessBoard(doc, fenBuilder) {
    const board = findLichessBoard(doc);
    if (!board) return null;

    const wrap = board.closest(".cg-wrap");
    const orientation = wrap && wrap.classList.contains("orientation-black") ? "black" : "white";
    const rect = board.getBoundingClientRect();
    const boardSize = rect.width || 0;

    const exactFen = inferLichessFenFromInputs(doc);
    if (exactFen) {
      const turn = exactFen.split(/\s+/)[1] === "b" ? "b" : "w";
      return {
        boardElement: board,
        orientation,
        fen: exactFen,
        turn,
        turnInferred: true,
      };
    }

    const pieceNodes = board.querySelectorAll("piece");
    const pieces = [];
    for (const node of pieceNodes) {
      const parsed = parseLichessPieceTransform(
        Array.from(node.classList),
        node.style ? node.style.transform : "",
        boardSize,
        orientation
      );
      if (parsed) {
        pieces.push(parsed);
      }
    }
    if (pieces.length === 0) return null;

    const turnInfo = inferLichessTurn(doc, pieces, boardSize, orientation);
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
    parseLichessPieceTransform,
    findLichessBoard,
    readLichessBoard,
  };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.VanguardLib = Object.assign(root.VanguardLib || {}, api);
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
