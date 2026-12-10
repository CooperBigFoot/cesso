(function (root) {
  function formatEvalScore(scoreCp, mateIn) {
    if (typeof mateIn === "number" && Number.isFinite(mateIn)) {
      if (mateIn === 0) return "#";
      return mateIn > 0 ? `M${mateIn}` : `-M${Math.abs(mateIn)}`;
    }
    if (typeof scoreCp !== "number" || !Number.isFinite(scoreCp)) {
      return "0.00";
    }
    const pawns = scoreCp / 100;
    if (Math.abs(pawns) < 0.005) {
      return "0.00";
    }
    const sign = pawns > 0 ? "+" : "";
    return `${sign}${pawns.toFixed(2)}`;
  }

  function evalToWhitePercent(scoreCp, mateIn) {
    if (typeof mateIn === "number" && Number.isFinite(mateIn)) {
      if (mateIn > 0) return 100;
      if (mateIn < 0) return 0;
      return 50;
    }
    if (typeof scoreCp !== "number" || !Number.isFinite(scoreCp)) {
      return 50;
    }
    const clamped = Math.max(-1200, Math.min(1200, scoreCp));
    const logistic = 1 / (1 + Math.exp(-clamped / 260));
    return Math.round(logistic * 1000) / 10;
  }

  const api = { formatEvalScore, evalToWhitePercent };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.VanguardLib = Object.assign(root.VanguardLib || {}, api);
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
