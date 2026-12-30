"""RECEIVER with web dashboard:  python broadcast.py  ->  http://<ip>:5000
Run this OR get_data.py (both use the same UDP port)."""
import threading

from flask import Flask, jsonify, render_template_string

from common import *
from get_data import history, receive

app = Flask(__name__)

# ---------------- WEB PAGE ----------------
PAGE = """<!doctype html><title>Traffic Monitor</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{font-family:sans-serif;margin:16px}table{border-collapse:collapse}
td,th{border:1px solid #999;padding:4px 8px;text-align:center}</style>
<h2>Semantic Traffic Monitoring</h2><div style="overflow:auto"><table id="t"></table></div>
<script>
async function refresh(){
  const d = await (await fetch('/data')).json();
  const row = (cells, tag) => '<tr>' + cells.map(c => `<${tag}>${c}</${tag}>`).join('') + '</tr>';
  document.getElementById('t').innerHTML = row(['Window', ...d.categories], 'th')
    + d.rows.map(r => row(r, 'td')).join('');
}
setInterval(refresh, 1000); refresh();
</script>"""


@app.route("/")
def index():
    return render_template_string(PAGE)


# ---------------- LATEST COUNTS AS JSON ----------------
@app.route("/data")
def data():
    rows = [[w] + counts for w, counts in list(history)[-20:]][::-1]
    return jsonify(categories=CATEGORIES, rows=rows)


if __name__ == "__main__":
    threading.Thread(target=receive, args=(load_model(),), daemon=True).start()
    app.run(host="0.0.0.0", port=5000)
