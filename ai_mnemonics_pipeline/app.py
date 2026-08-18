import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, send_from_directory

app = Flask(__name__)

BASE_DIR = Path(__file__).parent
DATASET  = BASE_DIR / "data" / "dataset.csv"
OUT_DIR  = BASE_DIR / "out_web"

_lock    = threading.Lock()
_proc    = None
_events  = []
_total   = 0
_current = 0
_done    = False
_error   = None

def _reset():
    global _proc, _events, _total, _current, _done, _error
    _proc    = None
    _events  = []
    _total   = 0
    _current = 0
    _done    = False
    _error   = None

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/generate", methods=["POST"])
def generate():
    global _proc, _total

    data     = request.get_json(force=True)
    levels   = data.get("levels", {})
    backend  = data.get("backend", "template")
    style    = data.get("style", "illustration")
    interests = data.get("interests", "").strip()

    if not levels:
        return jsonify({"error": "No levels selected"}), 400

    total = sum(int(v) for v in levels.values())
    if total == 0:
        return jsonify({"error": "Total words must be greater than 0"}), 400

    with _lock:
        if _proc and _proc.poll() is None:
            return jsonify({"error": "Generation already in progress"}), 409
        _reset()
        _total = total

    cefr_arg = ",".join(str(k) for k in levels.keys())
    values   = list(levels.values())

    cmd = [
        sys.executable,
        str(BASE_DIR / "pipeline.py"),
        "--dataset",          str(DATASET),
        "--out",              str(OUT_DIR),
        "--mnemonic_backend", backend,
        "--image_style",      style,
        "--cefr_level",       cefr_arg,
    ]

    if len(set(values)) == 1:
        cmd += ["--limit_per_level", str(values[0])]
    else:
        cmd += ["--limit", str(total)]

    if interests:
        cmd += ["--interests", interests]

    def _run():
        global _proc, _current, _total, _done, _error
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                cwd=str(BASE_DIR),
            )
            with _lock:
                _proc = proc

            for raw in proc.stdout:
                line = raw.rstrip()
                with _lock:
                    _events.append({"line": line})

                parts = line.split()
                if parts and "/" in parts[0]:
                    try:
                        cur, tot = parts[0].split("/")
                        with _lock:
                            _current = int(cur)
                            _total   = int(tot)
                    except (ValueError, IndexError):
                        pass

            proc.wait()
            with _lock:
                if proc.returncode != 0:
                    _error = f"Pipeline exited with code {proc.returncode}"
                _done = True
                _events.append({"done": True, "error": _error})

        except Exception as exc:
            with _lock:
                _error = str(exc)
                _done  = True
                _events.append({"done": True, "error": str(exc)})

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"total": total})

@app.route("/stream")
def stream():
    """Server-Sent Events endpoint consumed by the progress screen."""
    def _gen():
        sent = 0
        while True:
            with _lock:
                while sent < len(_events):
                    ev = dict(_events[sent])
                    ev.setdefault("total",   _total)
                    ev.setdefault("current", _current)
                    ev.setdefault("done",    False)
                    ev.setdefault("error",   None)
                    yield f"data: {json.dumps(ev)}\n\n"
                    sent += 1
                if _done and sent >= len(_events):
                    return
            time.sleep(0.1)

    return Response(
        _gen(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

@app.route("/cards")
def cards():
    """Return all generated cards from the last pipeline run."""
    results_path = OUT_DIR / "results.jsonl"
    if not results_path.exists():
        return jsonify([])

    cards_list = []
    with open(results_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    cards_list.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return jsonify(cards_list)

@app.route("/img/<path:filename>")
def serve_image(filename):
    """Serve a generated image by filename."""
    img_dir = OUT_DIR / "images"
    return send_from_directory(str(img_dir), filename)

if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    app.run(debug=True, port=5000, threaded=True)
