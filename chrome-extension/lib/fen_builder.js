(function (root) {
  function inferCastlingRights(grid) {
    let rights = "";
    if (grid[0][4] === "K") {
      if (grid[0][7] === "R") rights += "K";
      if (grid[0][0] === "R") rights += "Q";
    }
    if (grid[7][4] === "k") {
      if (grid[7][7] === "r") rights += "k";
      if (grid[7][0] === "r") rights += "q";
    }
    return rights || "-";
  }

  function buildFenFromPieces(pieces, turn) {
    const grid = Array.from({ length: 8 }, () => Array(8).fill(null));
    for (const item of pieces || []) {
      if (
        item &&
        Number.isInteger(item.file) &&
        Number.isInteger(item.rank) &&
        item.file >= 0 &&
        item.file <= 7 &&
        item.rank >= 0 &&
        item.rank <= 7 &&
        typeof item.piece === "string" &&
        item.piece.length === 1
      ) {
        grid[item.rank][item.file] = item.piece;
      }
    }

    const rows = [];
    for (let rank = 7; rank >= 0; rank -= 1) {
      let row = "";
      let empty = 0;
      for (let file = 0; file < 8; file += 1) {
        const cell = grid[rank][file];
        if (!cell) {
          empty += 1;
        } else {
          if (empty > 0) {
            row += String(empty);
            empty = 0;
          }
          row += cell;
        }
      }
      if (empty > 0) {
        row += String(empty);
      }
      rows.push(row);
    }

    const side = turn === "b" ? "b" : "w";
    const castling = inferCastlingRights(grid);
    return `${rows.join("/")} ${side} ${castling} - 0 1`;
  }

  function replaceFenTurn(fen, turn) {
    if (typeof fen !== "string") return fen;
    const parts = fen.trim().split(/\s+/);
    if (parts.length < 2) return fen;
    parts[1] = turn === "b" ? "b" : "w";
    return parts.join(" ");
  }

  const api = { buildFenFromPieces, inferCastlingRights, replaceFenTurn };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.VanguardLib = Object.assign(root.VanguardLib || {}, api);
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
