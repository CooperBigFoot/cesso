(function () {
  const lib = globalThis.VanguardLib;
  if (!lib) return;

  const OVERLAY_ID = "vanguard-best-move-overlay";
  let lastSerializedState = "";
  let currentBoardElement = null;
  let currentOrientation = "white";
  let currentStatus = "paused";
  let debounceTimer = null;

  function clearArrow() {
    const existing = document.getElementById(OVERLAY_ID);
    if (existing && existing.parentNode) {
      existing.parentNode.removeChild(existing);
    }
  }

  function renderArrow(uci, orientation) {
    clearArrow();
    if (currentStatus !== "active" || !currentBoardElement || !uci) {
      return;
    }

    const viewSize = 800;
    const geom = lib.computeArrowGeometry(uci, orientation || currentOrientation, viewSize);
    if (!geom) return;

    const dx = geom.x2 - geom.x1;
    const dy = geom.y2 - geom.y1;
    const dist = Math.hypot(dx, dy);
    if (dist < 1) return;

    const headLength = 34;
    const shaftEndX = geom.x2 - (dx / dist) * (headLength * 0.72);
    const shaftEndY = geom.y2 - (dy / dist) * (headLength * 0.72);
    const startOffset = 18;
    const shaftStartX = geom.x1 + (dx / dist) * startOffset;
    const shaftStartY = geom.y1 + (dy / dist) * startOffset;

    const angle = Math.atan2(dy, dx);
    const headWidth = 22;
    const tipX = geom.x2;
    const tipY = geom.y2;
    const baseX = geom.x2 - Math.cos(angle) * headLength;
    const baseY = geom.y2 - Math.sin(angle) * headLength;
    const leftX = baseX - Math.sin(angle) * headWidth;
    const leftY = baseY + Math.cos(angle) * headWidth;
    const rightX = baseX + Math.sin(angle) * headWidth;
    const rightY = baseY - Math.cos(angle) * headWidth;

    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.id = OVERLAY_ID;
    svg.setAttribute("viewBox", `0 0 ${viewSize} ${viewSize}`);
    svg.setAttribute("aria-hidden", "true");
    svg.style.position = "absolute";
    svg.style.inset = "0";
    svg.style.width = "100%";
    svg.style.height = "100%";
    svg.style.pointerEvents = "none";
    svg.style.zIndex = "9999";

    const line = document.createElementNS(svgNS, "line");
    line.setAttribute("x1", String(shaftStartX));
    line.setAttribute("y1", String(shaftStartY));
    line.setAttribute("x2", String(shaftEndX));
    line.setAttribute("y2", String(shaftEndY));
    line.setAttribute("stroke", "rgba(16, 185, 129, 0.88)");
    line.setAttribute("stroke-width", "18");
    line.setAttribute("stroke-linecap", "round");

    const head = document.createElementNS(svgNS, "polygon");
    head.setAttribute("points", `${tipX},${tipY} ${leftX},${leftY} ${rightX},${rightY}`);
    head.setAttribute("fill", "rgba(16, 185, 129, 0.94)");

    svg.appendChild(line);
    svg.appendChild(head);

    const computed = window.getComputedStyle(currentBoardElement);
    if (computed.position === "static") {
      currentBoardElement.style.position = "relative";
    }
    currentBoardElement.appendChild(svg);
  }

  function collectSnapshot() {
    const url = window.location.href;
    const host = window.location.hostname.toLowerCase();
    const isChessCom = host === "www.chess.com" || host === "chess.com";
    const liveSignals = isChessCom ? lib.detectChessComLiveSignals(document) : {};
    const guard = lib.classifyPage(url, liveSignals);

    if (guard.status !== "active") {
      currentStatus = "paused";
      currentBoardElement = null;
      clearArrow();
      return {
        status: "paused",
        site: guard.site,
        mode: guard.mode,
        reason: guard.reason,
        fen: null,
        orientation: "white",
        turn: "w",
        turnInferred: false,
        url,
      };
    }

    const boardData =
      guard.site === "chesscom"
        ? lib.readChessComBoard(document, lib)
        : lib.readLichessBoard(document, lib);

    if (!boardData) {
      currentStatus = "paused";
      currentBoardElement = null;
      clearArrow();
      return {
        status: "paused",
        site: guard.site,
        mode: "no_board",
        reason: "Waiting for chessboard to load...",
        fen: null,
        orientation: "white",
        turn: "w",
        turnInferred: false,
        url,
      };
    }

    currentStatus = "active";
    currentBoardElement = boardData.boardElement;
    currentOrientation = boardData.orientation;
    return {
      status: "active",
      site: guard.site,
      mode: guard.mode,
      reason: null,
      fen: boardData.fen,
      orientation: boardData.orientation,
      turn: boardData.turn,
      turnInferred: boardData.turnInferred,
      url,
    };
  }

  function emitSnapshot(force) {
    const payload = collectSnapshot();
    const serialized = JSON.stringify(payload);
    if (!force && serialized === lastSerializedState) {
      return;
    }
    lastSerializedState = serialized;
    chrome.runtime.sendMessage({ type: "BOARD_STATE", payload }).catch(() => {});
  }

  function scheduleEmit() {
    if (debounceTimer !== null) {
      window.clearTimeout(debounceTimer);
    }
    debounceTimer = window.setTimeout(() => {
      debounceTimer = null;
      emitSnapshot(false);
    }, 100);
  }

  chrome.runtime.onMessage.addListener((message) => {
    if (!message || typeof message.type !== "string") return;
    if (message.type === "REQUEST_SNAPSHOT") {
      emitSnapshot(true);
      return;
    }
    if (message.type === "SET_ARROW") {
      renderArrow(message.uci, message.orientation);
      return;
    }
    if (message.type === "CLEAR_ARROW") {
      clearArrow();
    }
  });

  const observer = new MutationObserver(() => {
    scheduleEmit();
  });
  if (document.body) {
    observer.observe(document.body, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["class", "style"],
    });
  }

  window.setInterval(() => {
    emitSnapshot(false);
  }, 600);

  emitSnapshot(true);
})();
