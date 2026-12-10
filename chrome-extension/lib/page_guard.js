(function (root) {
  function classifyPage(urlString, liveSignals) {
    const signals = liveSignals || {};
    let parsed;
    try {
      parsed = new URL(urlString);
    } catch (_err) {
      return {
        status: "paused",
        site: null,
        mode: "unsupported",
        reason: "Open a Chess.com analysis/review or Lichess analysis/study page.",
      };
    }

    const host = parsed.hostname.toLowerCase();
    const pathname = parsed.pathname.toLowerCase();

    if (host === "www.chess.com" || host === "chess.com") {
      if (
        pathname.startsWith("/analysis") ||
        pathname.startsWith("/a/") ||
        pathname === "/a" ||
        pathname.startsWith("/classroom")
      ) {
        return { status: "active", site: "chesscom", mode: "analysis", reason: null };
      }

      if (pathname.startsWith("/play/") || pathname === "/play" || pathname.startsWith("/live")) {
        return {
          status: "paused",
          site: "chesscom",
          mode: "live_blocked",
          reason: "Paused during live play (fair-play guardrail).",
        };
      }

      if (pathname.startsWith("/game/")) {
        if (signals.hasActiveClock) {
          return {
            status: "paused",
            site: "chesscom",
            mode: "live_blocked",
            reason: "Paused: active game clock detected (fair-play guardrail).",
          };
        }
        if (signals.hasActiveControls) {
          return {
            status: "paused",
            site: "chesscom",
            mode: "live_blocked",
            reason: "Paused: live game controls detected (fair-play guardrail).",
          };
        }
        if (!signals.isFinishedConfirmed) {
          return {
            status: "paused",
            site: "chesscom",
            mode: "unconfirmed_game",
            reason: "Paused: waiting for confirmed finished game state on /game/ page.",
          };
        }
        return { status: "active", site: "chesscom", mode: "game_review", reason: null };
      }

      return {
        status: "paused",
        site: "chesscom",
        mode: "unsupported",
        reason: "Paused: navigate to a completed game review, /analysis, /a/, or /classroom page.",
      };
    }

    if (host === "lichess.org" || host === "www.lichess.org") {
      if (pathname.startsWith("/analysis") || pathname.startsWith("/study/")) {
        return { status: "active", site: "lichess", mode: "analysis", reason: null };
      }
      return {
        status: "paused",
        site: "lichess",
        mode: "unsupported",
        reason: "Paused: Lichess support is limited to /analysis and /study pages (fair-play guardrail).",
      };
    }

    return {
      status: "paused",
      site: null,
      mode: "unsupported",
      reason: "Open a Chess.com analysis/review or Lichess analysis/study page.",
    };
  }

  const api = { classifyPage };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.VanguardLib = Object.assign(root.VanguardLib || {}, api);
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
