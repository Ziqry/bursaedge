// BursaEdge Maybank Reader: READ-ONLY.
// Runs only inside the Live Quotes grid frame (csmsq.aspx). It reads the text of quote cells
// identified by their jqGrid field name (td[aria-describedby="grid_id_<field>"]) and nothing else:
// no clicks, no typing, no form fields, no cookies, no network calls to Maybank.
(() => {
  "use strict";

  const FIELDS = [
    "stock_code", "stock_name", "prv_close", "buy", "bq", "sell", "sq",
    "ldp", "lv", "volt", "vwap", "to", "stat", "idss_ind", "sya_ind", "ftm",
  ];
  const SEND_EVERY_MS = 15000;

  function cellValue(tr, field) {
    const td = tr.querySelector(`td[aria-describedby="grid_id_${field}"]`);
    if (!td) return null;
    const title = td.getAttribute("title");
    return (title !== null && title !== "" ? title : td.textContent || "").trim();
  }

  function readGrid() {
    const grid = document.getElementById("grid_id");
    if (!grid) return [];
    const rows = [];
    for (const tr of grid.querySelectorAll("tr.jqgrow")) {
      const row = {};
      for (const f of FIELDS) {
        const v = cellValue(tr, f);
        if (v !== null) row[f] = v;
      }
      if (row.stock_code) rows.push(row);
    }
    return rows;
  }

  function send() {
    const rows = readGrid();
    if (rows.length === 0) return;
    chrome.runtime.sendMessage({
      type: "bursaedge-quotes",
      payload: { captured_ts: new Date().toISOString(), rows },
    });
  }

  // Wait for the grid to exist, then send on a fixed cadence. The page itself keeps the grid
  // updated over its own connection; we only read what is already on screen.
  const timer = setInterval(() => {
    if (document.getElementById("grid_id")) send();
  }, SEND_EVERY_MS);
  window.addEventListener("pagehide", () => clearInterval(timer));
})();
