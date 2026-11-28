"""Optional root Syzygy endgame tablebase probing via python-chess."""

from pathlib import Path

import chess
import chess.syzygy


class RootSyzygy:
    """Probes local 3-4-5 piece Syzygy tablebases at the search root."""

    def __init__(self, path: str | None = None) -> None:
        self._tb: chess.syzygy.Tablebase | None = None
        self.path: str = ""
        if path:
            self.load(path)

    def load(self, path: str) -> bool:
        """Load Syzygy tables from directory if present and valid."""
        self.close()
        cleaned = path.strip()
        if not cleaned:
            return False
        p = Path(cleaned)
        if not p.is_dir():
            return False
        tb = chess.syzygy.open_tablebase(str(p))
        self._tb = tb
        self.path = str(p)
        return True

    def close(self) -> None:
        if self._tb is not None:
            self._tb.close()
            self._tb = None
            self.path = ""

    def probe_best_move(self, fen: str) -> tuple[str, int] | None:
        """Return (best_uci, cp_equivalent_score) for a <=5-piece root position, or None."""
        if self._tb is None:
            return None
        board = chess.Board(fen)
        if board.castling_rights or chess.popcount(board.occupied) > 5:
            return None
        try:
            root_wdl = self._tb.probe_wdl(board)
        except (KeyError, chess.syzygy.MissingTableError):
            return None

        best_move = None
        best_rank: tuple[int, int] | None = None
        for move in board.legal_moves:
            board.push(move)
            try:
                if board.is_checkmate():
                    return move.uci(), 29999
                child_wdl = -self._tb.probe_wdl(board)
                child_dtz = -self._tb.probe_dtz(board)
            except (KeyError, chess.syzygy.MissingTableError):
                board.pop()
                return None
            board.pop()

            # Prefer winning WDL and shortest DTZ; for drawn/losing, prefer longest DTZ
            if child_wdl > 0:
                rank = (child_wdl, -abs(child_dtz))
            elif child_wdl < 0:
                rank = (child_wdl, abs(child_dtz))
            else:
                rank = (0, 0)

            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_move = move

        if best_move is None:
            return None
        score_map = {2: 15000, 1: 500, 0: 0, -1: -500, -2: -15000}
        return best_move.uci(), score_map.get(root_wdl, 0)
