# BursaEdge Maybank Reader (read-only)

Reads the **Live Quotes** grid from your own logged-in Maybank page and sends it to BursaEdge
running on this PC (`http://127.0.0.1:8000`). It never logs in, clicks, types, reads cookies or
passwords, opens its own connection to Maybank, or touches the order/account functions.

## Install (Chrome or Edge)

1. Open `chrome://extensions` (or `edge://extensions`).
2. Turn on **Developer mode**.
3. Click **Load unpacked** and choose this folder (`extension/maybank-reader`).
4. Log in to Maybank yourself and open **Live Quotes** as usual. Pick the list you want to watch
   (for example your watchlist, or "Most Active"). Only stocks shown in the grid are captured.
5. Make sure BursaEdge's API is running, then open <http://127.0.0.1:8000/data-health>:
   "Maybank live feed" should turn **ok** within about 15 seconds.

To stop it, close the Maybank tab or switch the extension off.

## Notes

- Quantities on the page are in lots of 100 shares; BursaEdge converts them to shares.
- If Maybank changes the page layout, the feed goes silent and Data health shows it.
  BursaEdge then falls back to Yahoo (delayed).
- Personal use only. Prices stay on your PC.
