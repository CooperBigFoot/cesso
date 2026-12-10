(function (root) {
  function squareToCenter(square, orientation, boardSize) {
    if (typeof square !== "string" || square.length !== 2) return null;
    const file = square.charCodeAt(0) - 97;
    const rank = Number(square[1]) - 1;
    if (file < 0 || file > 7 || !Number.isInteger(rank) || rank < 0 || rank > 7) {
      return null;
    }
    const cell = boardSize / 8;
    const col = orientation === "black" ? 7 - file : file;
    const row = orientation === "black" ? rank : 7 - rank;
    return {
      x: (col + 0.5) * cell,
      y: (row + 0.5) * cell,
    };
  }

  function computeArrowGeometry(uci, orientation, boardSize) {
    const size = Number(boardSize) > 0 ? Number(boardSize) : 800;
    if (typeof uci !== "string" || !/^[a-h][1-8][a-h][1-8][qrbn]?$/.test(uci)) {
      return null;
    }
    const from = squareToCenter(uci.slice(0, 2), orientation, size);
    const to = squareToCenter(uci.slice(2, 4), orientation, size);
    if (!from || !to) return null;
    return {
      x1: from.x,
      y1: from.y,
      x2: to.x,
      y2: to.y,
    };
  }

  const api = { computeArrowGeometry, squareToCenter };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.VanguardLib = Object.assign(root.VanguardLib || {}, api);
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
