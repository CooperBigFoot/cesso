(function () {
  const lib = globalThis.VanguardLib;
  if (!lib) return;

  const BRIDGE_BASE = "http://127.0.0.1:8766";
  const FAST_MOVETIME_MS = 140;
  const DEEP_MOVETIME_MS = 1400;

  const els = {
    serverStatus: document.getElementById("server-status"),
    serverStatusText: document.getElementById("server-status-text"),
    offlineBanner: document.getElementById("offline-banner"),
    launchCommand: document.getElementById("launch-command"),
    copyCommandBtn: document.getElementById("copy-command-btn"),
    retryHealthBtn: document.getElementById("retry-health-btn"),
    pausedBanner: document.getElementById("paused-banner"),
    pausedReason: document.getElementById("paused-reason"),
    analysisMain: document.getElementById("analysis-main"),
    evalScore: document.getElementById("eval-score"),
    evalDepth: document.getElementById("eval-depth"),
    evalStage: document.getElementById("eval-stage"),
    evalBarWhite: document.getElementById("eval-bar-white"),
    arrowToggle: document.getElementById("arrow-toggle"),
    turnIndicator: document.getElementById("turn-indicator"),
    turnButtons: Array.from(document.querySelectorAll(".seg-btn")),
    gameOverNotice: document.getElementById("game-over-notice"),
    linesList: document.getElementById("lines-list"),
  };

  let activeTabId = null;
  let boardState = null;
  let serverOnline = false;
  let showArrow = true;
  let turnOverride = "auto";
  let lastBestUci = null;
  let lastAnalyzedFen = null;
  let requestSeq = 0;
  let activeController = null;

  function setServerOnline(online) {
    serverOnline = online;
    els.serverStatus.classList.toggle("status-online", online);
    els.serverStatus.classList.toggle("status-offline", !online);
    els.serverStatusText.textContent = online ? "Connected" : "Offline";
    els.offlineBanner.classList.toggle("hidden", online);
  }

  async function checkHealth() {
    try {
      const resp = await fetch(`${BRIDGE_BASE}/api/health`, { cache: "no-store" });
      if (!resp.ok) {
        setServerOnline(false);
        return false;
      }
      const data = await resp.json();
      const ok = data && data.status === "ok" && data.profile === "vanguard-v2";
      setServerOnline(Boolean(ok));
      return Boolean(ok);
    } catch (_err) {
      setServerOnline(false);
      return false;
    }
  }

  function clearBoardArrow(resetBest) {
    if (resetBest) {
      lastBestUci = null;
    }
    if (typeof activeTabId === "number") {
      chrome.runtime.sendMessage({ type: "CLEAR_ARROW", tabId: activeTabId }).catch(() => {});
    }
  }

  function syncBoardArrow(uci) {
    lastBestUci = uci || null;
    if (
      !showArrow ||
      !uci ||
      !boardState ||
      boardState.status !== "active" ||
      typeof activeTabId !== "number"
    ) {
      clearBoardArrow(false);
      return;
    }
    chrome.runtime
      .sendMessage({
        type: "SET_ARROW",
        tabId: activeTabId,
        uci,
        orientation: boardState.orientation || "white",
      })
      .catch(() => {});
  }

  function getEffectiveFen() {
    if (!boardState || boardState.status !== "active" || !boardState.fen) {
      return null;
    }
    if (turnOverride === "w" || turnOverride === "b") {
      return lib.replaceFenTurn(boardState.fen, turnOverride);
    }
    return boardState.fen;
  }

  function updateTurnDisplay() {
    if (!boardState || boardState.status !== "active") {
      els.turnIndicator.textContent = "Turn: —";
      return;
    }
    const effectiveTurn = turnOverride === "auto" ? boardState.turn : turnOverride;
    const label = effectiveTurn === "b" ? "Black" : "White";
    const suffix = turnOverride !== "auto" ? " (manual)" : boardState.turnInferred ? "" : " (default)";
    els.turnIndicator.textContent = `Turn: ${label}${suffix}`;
  }

  function renderAnalysis(data) {
    if (!data) return;

    if (data.game_over) {
      const reason = data.game_over_reason === "checkmate" ? "Checkmate" : "Stalemate";
      els.evalScore.textContent = data.game_over_reason === "checkmate" ? "#" : "0.00";
      els.evalDepth.textContent = "Final";
      els.evalStage.textContent = "game over";
      els.evalBarWhite.style.width =
        data.game_over_reason === "checkmate" ? (data.turn === "w" ? "0%" : "100%") : "50%";
      els.gameOverNotice.textContent = reason;
      els.gameOverNotice.classList.remove("hidden");
      els.linesList.innerHTML = "";
      clearBoardArrow(true);
      return;
    }

    els.gameOverNotice.classList.add("hidden");
    els.evalScore.textContent = lib.formatEvalScore(data.score_cp, data.mate_in);
    els.evalDepth.textContent = `Depth ${data.depth || 0}`;
    els.evalStage.textContent = data.stage === "fast" ? "preview" : "deep";
    els.evalBarWhite.style.width = `${lib.evalToWhitePercent(data.score_cp, data.mate_in)}%`;

    els.linesList.innerHTML = "";
    const lines = Array.isArray(data.lines) ? data.lines : [];
    for (const line of lines) {
      const li = document.createElement("li");
      li.className = `line-item rank-${line.rank}`;

      const rankEl = document.createElement("span");
      rankEl.className = "line-rank";
      rankEl.textContent = `#${line.rank}`;

      const evalEl = document.createElement("span");
      evalEl.className = "line-eval";
      evalEl.textContent = lib.formatEvalScore(line.score_cp, line.mate_in);

      const movesEl = document.createElement("div");
      movesEl.className = "line-moves";

      const bestEl = document.createElement("div");
      bestEl.className = "line-best-san";
      bestEl.textContent = line.san || line.uci;

      const pvEl = document.createElement("div");
      pvEl.className = "line-pv";
      pvEl.textContent = Array.isArray(line.pv_san) ? line.pv_san.slice(0, 8).join(" ") : "";

      movesEl.appendChild(bestEl);
      movesEl.appendChild(pvEl);
      li.appendChild(rankEl);
      li.appendChild(evalEl);
      li.appendChild(movesEl);
      els.linesList.appendChild(li);
    }

    const bestUci = lines.length > 0 ? lines[0].uci : null;
    syncBoardArrow(bestUci);
  }

  async function requestStage(fen, movetimeMs, stage, seq, controller) {
    const resp = await fetch(`${BRIDGE_BASE}/api/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        fen,
        movetime_ms: movetimeMs,
        multipv: 3,
        stage,
      }),
      signal: controller.signal,
    });
    if (!resp.ok) {
      return null;
    }
    const data = await resp.json();
    if (seq !== requestSeq || data.cancelled) {
      return null;
    }
    setServerOnline(true);
    return data;
  }

  async function runTwoStageAnalysis(fen) {
    if (activeController) {
      activeController.abort();
    }
    const seq = ++requestSeq;
    const controller = new AbortController();
    activeController = controller;
    lastAnalyzedFen = fen;
    clearBoardArrow(true);
    els.evalStage.textContent = "searching";

    try {
      const fastResult = await requestStage(fen, FAST_MOVETIME_MS, "fast", seq, controller);
      if (!fastResult || seq !== requestSeq) return;
      renderAnalysis(fastResult);
      if (fastResult.game_over) return;

      const deepResult = await requestStage(fen, DEEP_MOVETIME_MS, "deep", seq, controller);
      if (!deepResult || seq !== requestSeq) return;
      renderAnalysis(deepResult);
    } catch (err) {
      if (err && err.name === "AbortError") {
        return;
      }
      setServerOnline(false);
    }
  }

  function applyBoardState(tabId, payload) {
    if (activeTabId !== null && activeTabId !== tabId) {
      clearBoardArrow(true);
      lastAnalyzedFen = null;
    }
    activeTabId = tabId;
    boardState = payload;
    updateTurnDisplay();

    if (!payload || payload.status !== "active" || !payload.fen) {
      if (activeController) {
        activeController.abort();
      }
      requestSeq += 1;
      lastAnalyzedFen = null;
      els.pausedBanner.classList.remove("hidden");
      els.pausedReason.textContent =
        (payload && payload.reason) ||
        "Open a Chess.com analysis/review or Lichess analysis/study page.";
      els.analysisMain.classList.add("hidden");
      clearBoardArrow(true);
      return;
    }

    els.pausedBanner.classList.add("hidden");
    els.analysisMain.classList.remove("hidden");

    const effectiveFen = getEffectiveFen();
    if (effectiveFen && effectiveFen !== lastAnalyzedFen) {
      runTwoStageAnalysis(effectiveFen);
    } else if (lastBestUci) {
      syncBoardArrow(lastBestUci);
    }
  }

  els.arrowToggle.addEventListener("change", () => {
    showArrow = els.arrowToggle.checked;
    chrome.storage.local.set({ showArrow }).catch(() => {});
    if (showArrow && lastBestUci) {
      syncBoardArrow(lastBestUci);
    } else {
      clearBoardArrow(false);
    }
  });

  for (const btn of els.turnButtons) {
    btn.addEventListener("click", () => {
      turnOverride = btn.getAttribute("data-turn-mode") || "auto";
      for (const other of els.turnButtons) {
        other.classList.toggle("active", other === btn);
      }
      updateTurnDisplay();
      const effectiveFen = getEffectiveFen();
      if (effectiveFen) {
        runTwoStageAnalysis(effectiveFen);
      }
    });
  }

  els.copyCommandBtn.addEventListener("click", () => {
    const cmd = els.launchCommand.textContent || "";
    navigator.clipboard.writeText(cmd).then(() => {
      els.copyCommandBtn.textContent = "Copied";
      window.setTimeout(() => {
        els.copyCommandBtn.textContent = "Copy";
      }, 1500);
    }).catch(() => {});
  });

  els.retryHealthBtn.addEventListener("click", async () => {
    const ok = await checkHealth();
    const effectiveFen = getEffectiveFen();
    if (ok && effectiveFen) {
      runTwoStageAnalysis(effectiveFen);
    }
  });

  chrome.runtime.onMessage.addListener((message) => {
    if (!message || message.type !== "BOARD_STATE_UPDATE") return;
    applyBoardState(message.tabId, message.payload);
  });

  chrome.storage.local.get(["showArrow"], (stored) => {
    if (typeof stored.showArrow === "boolean") {
      showArrow = stored.showArrow;
      els.arrowToggle.checked = showArrow;
    }
  });

  checkHealth();
  window.setInterval(async () => {
    if (!serverOnline) {
      const ok = await checkHealth();
      const effectiveFen = getEffectiveFen();
      if (ok && effectiveFen) {
        runTwoStageAnalysis(effectiveFen);
      }
    }
  }, 5000);

  chrome.runtime.sendMessage({ type: "GET_ACTIVE_STATE" }, (resp) => {
    if (chrome.runtime.lastError) return;
    if (resp) {
      applyBoardState(resp.tabId, resp.payload);
    }
  });
})();
