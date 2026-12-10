const tabStates = new Map();

function configureSidePanelBehavior() {
  if (chrome.sidePanel && chrome.sidePanel.setPanelBehavior) {
    chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {});
  }
}

chrome.runtime.onInstalled.addListener(configureSidePanelBehavior);
chrome.runtime.onStartup.addListener(configureSidePanelBehavior);
configureSidePanelBehavior();

function notifySidePanel(message) {
  chrome.runtime.sendMessage(message).catch(() => {});
}

function requestTabSnapshot(tabId) {
  if (typeof tabId !== "number") return;
  chrome.tabs.sendMessage(tabId, { type: "REQUEST_SNAPSHOT" }).catch(() => {
    notifySidePanel({
      type: "BOARD_STATE_UPDATE",
      tabId,
      payload: {
        status: "paused",
        site: null,
        mode: "unsupported",
        reason: "Open a Chess.com analysis/review or Lichess analysis/study page.",
        fen: null,
        orientation: "white",
        turn: "w",
        turnInferred: false,
        url: "",
      },
    });
  });
}

chrome.tabs.onRemoved.addListener((tabId) => {
  tabStates.delete(tabId);
});

chrome.tabs.onActivated.addListener(({ tabId }) => {
  if (tabStates.has(tabId)) {
    notifySidePanel({
      type: "BOARD_STATE_UPDATE",
      tabId,
      payload: tabStates.get(tabId),
    });
  }
  requestTabSnapshot(tabId);
});

chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (tab && tab.active && (changeInfo.url || changeInfo.status === "complete")) {
    requestTabSnapshot(tabId);
  }
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!message || typeof message.type !== "string") return false;

  if (message.type === "BOARD_STATE" && sender.tab && typeof sender.tab.id === "number") {
    const tabId = sender.tab.id;
    tabStates.set(tabId, message.payload);
    if (sender.tab.active) {
      notifySidePanel({
        type: "BOARD_STATE_UPDATE",
        tabId,
        payload: message.payload,
      });
    }
    return false;
  }

  if (message.type === "GET_ACTIVE_STATE") {
    chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
      const tab = tabs && tabs[0];
      if (!tab || typeof tab.id !== "number") {
        sendResponse({ tabId: null, payload: null });
        return;
      }
      const cached = tabStates.get(tab.id) || null;
      requestTabSnapshot(tab.id);
      sendResponse({ tabId: tab.id, payload: cached });
    });
    return true;
  }

  if (message.type === "SET_ARROW" || message.type === "CLEAR_ARROW") {
    const targetTabId = message.tabId;
    if (typeof targetTabId === "number") {
      chrome.tabs.sendMessage(targetTabId, message).catch(() => {});
    }
    return false;
  }

  return false;
});
