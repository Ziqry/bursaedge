// Forwards snapshots from the content script to BursaEdge on this PC only.
const ENDPOINT = "http://127.0.0.1:8000/api/maybank/quotes";

chrome.runtime.onMessage.addListener((msg) => {
  if (!msg || msg.type !== "bursaedge-quotes") return;
  fetch(ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(msg.payload),
  })
    .then((r) => r.json())
    .then((j) =>
      chrome.storage?.session?.set?.({
        last: { at: new Date().toISOString(), rows: msg.payload.rows.length, ok: true, j },
      })
    )
    .catch((e) =>
      chrome.storage?.session?.set?.({ last: { at: new Date().toISOString(), ok: false, err: String(e) } })
    );
});
