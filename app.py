#!/usr/bin/env python3
"""ARP-Shield Web Dashboard.

A thin Flask web wrapper around the exact same Engine detection logic used
and validated in arp_shield_cli.py (see arp_shield_cli.py in this folder,
and Chapter 13 / Chapter 14 of the graduation report). This is the
"Presentation Tier" extension mentioned in the Architectural Design chapter:
the detection logic itself is untouched, only a second, web-based front end
is added alongside the existing CLI.

Run:
    python3 app.py                 # demo mode (simulated traffic, no root needed)
    sudo python3 app.py --iface eth0   # live capture (needs root + scapy)

Then open http://127.0.0.1:5000
"""
import argparse
import functools
import hashlib
import os
import secrets
import sys
import threading
import time

from flask import Flask, jsonify, send_from_directory, request, session, redirect, url_for, Response

from arp_shield_cli import Engine, demo_events

app = Flask(__name__, static_folder="static")
app.secret_key = os.environ.get("SECRET_KEY", secrets.token_hex(32))

# --------------------------------------------------------------------- auth
# Real, server-side login: the password is never sent to the browser in the
# clear and never appears in the page's HTML/JS source (unlike a client-side
# "login screen" on a static page, which can always be bypassed by reading
# the source). Change the credentials with environment variables on your
# host (Render: Dashboard -> your service -> Environment):
#   DASH_USER=your_username   DASH_PASS=your_password
DASH_USER = os.environ.get("DASH_USER", "admin")
DASH_PASS_HASH = hashlib.sha256(os.environ.get("DASH_PASS", "arpshield2026").encode()).hexdigest()


def check_login(username, password):
    return username == DASH_USER and hashlib.sha256(password.encode()).hexdigest() == DASH_PASS_HASH


def login_required(view):
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("logged_in"):
            if request.path.startswith("/api/"):
                return jsonify({"error": "unauthorized"}), 401
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


LOGIN_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>ARP-Shield — Sign in</title><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root{ --navy:#1F4E79; --navy-dark:#163a59; --accent:#2E74B5; --bg:#0b1220; --panel:#121a2b; --border:#223049; --text:#e7edf5; --muted:#8ea0bb; --red:#dc2626; }
  *{box-sizing:border-box} body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:var(--bg);color:var(--text);font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
  .card{background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:36px 34px;width:340px;box-shadow:0 20px 60px rgba(0,0,0,.4)}
  h1{font-size:19px;margin:0 0 4px}
  p.sub{color:var(--muted);font-size:13px;margin:0 0 22px}
  label{font-size:12.5px;color:var(--muted);display:block;margin-bottom:6px;margin-top:14px}
  input{width:100%;padding:10px 12px;border-radius:8px;border:1px solid var(--border);background:#0f1627;color:var(--text);font-size:14px}
  button{width:100%;margin-top:22px;padding:11px;border:none;border-radius:8px;background:var(--accent);color:#fff;font-weight:600;font-size:14px;cursor:pointer}
  button:hover{filter:brightness(1.1)}
  .err{background:rgba(220,38,38,.12);border:1px solid rgba(220,38,38,.4);color:#f87171;padding:8px 12px;border-radius:8px;font-size:13px;margin-top:16px}
</style></head><body>
<form class="card" method="post">
  <h1>🛡️ ARP-Shield</h1>
  <p class="sub">Sign in to the control panel</p>
  __ERROR_HTML__
  <label>Username</label><input name="username" autofocus required>
  <label>Password</label><input name="password" type="password" required>
  <button type="submit">Sign in</button>
</form></body></html>"""

STATE = {
    "engine": Engine(),
    "mode": "DEMO (simulated)",
    "iface": "eth0",
    "started": time.time(),
    "now": 0.0,      # the engine's own clock (simulated time in demo mode, elapsed wall time in live mode)
    "live_error": None,
}
LOCK = threading.Lock()


# --------------------------------------------------------------------- demo driver
def run_demo_loop():
    """Continuously replays the same demo_events() script used by the CLI's
    --demo mode, looping forever so the dashboard always has something to show."""
    events = demo_events()
    duration = events[-1][0] + 15
    loop_start = time.time()
    while True:
        with LOCK:
            if STATE["mode"] != "DEMO (simulated)":
                return  # a live capture was started instead; stop driving demo data
            e = STATE["engine"]
            now = (time.time() - loop_start) * 2.0  # 2x speed, same as CLI default
            if now > duration:
                # restart the loop with a fresh engine so alerts/bindings don't grow forever
                STATE["engine"] = Engine()
                STATE["started"] = time.time()
                loop_start = time.time()
                now = 0
                e = STATE["engine"]
            for (t, ip, mac, op) in events:
                if t <= now:
                    pass
            # replay only newly-due events using an index cached on the engine object
            idx = getattr(e, "_demo_idx", 0)
            while idx < len(events) and events[idx][0] <= now:
                t, ip, mac, op = events[idx]
                e.handle(t, ip, mac, op)
                idx += 1
            e._demo_idx = idx
            STATE["now"] = now
        time.sleep(0.25)


# --------------------------------------------------------------------- live driver
def run_live_capture(iface):
    try:
        from scapy.all import sniff, ARP
    except ImportError:
        with LOCK:
            STATE["live_error"] = "Scapy is not installed (pip install scapy)."
        return
    start = time.time()
    with LOCK:
        STATE["engine"] = Engine()
        STATE["started"] = start
        STATE["mode"] = "LIVE"
        STATE["iface"] = iface
        STATE["live_error"] = None

    def cb(p):
        if p.haslayer(ARP):
            with LOCK:
                t = time.time() - start
                STATE["engine"].handle(t, p[ARP].psrc, p[ARP].hwsrc.lower(), p[ARP].op)
                STATE["now"] = t

    try:
        sniff(iface=iface, filter="arp", prn=cb, store=0)
    except Exception as exc:  # no root / bad interface / sandboxed network
        with LOCK:
            STATE["live_error"] = f"Live capture failed on '{iface}': {exc}. Falling back to demo mode."
            STATE["mode"] = "DEMO (simulated)"
        threading.Thread(target=run_demo_loop, daemon=True).start()


# --------------------------------------------------------------------- API
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        if check_login(request.form.get("username", ""), request.form.get("password", "")):
            session["logged_in"] = True
            return redirect(request.args.get("next") or url_for("index"))
        err = '<div class="err">Wrong username or password.</div>'
        return Response(LOGIN_PAGE.replace("__ERROR_HTML__", err), mimetype="text/html"), 401
    return Response(LOGIN_PAGE.replace("__ERROR_HTML__", ""), mimetype="text/html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/api/state")
@login_required
def api_state():
    with LOCK:
        e = STATE["engine"]
        now = (time.time() - STATE["started"]) if STATE["mode"] == "LIVE" else STATE["now"]
        bindings = []
        for ip, b in e.bindings.items():
            bindings.append({
                "ip": ip, "mac": b["mac"], "status": b["status"],
                "suspect": b["suspect"], "age": round(now - b["last"], 1),
            })
        bindings.sort(key=lambda r: tuple(int(p) for p in r["ip"].split(".")))
        alerts = [{"t": round(t, 2), "kind": kind, "msg": msg} for (t, kind, msg) in e.alerts[-50:]]
        bad = sum(1 for b in bindings if b["status"] != "SAFE")
        recent_alert = bool(e.alerts) and (now - e.alerts[-1][0] < 15)
        status = "ALERT" if (bad or recent_alert) else "MONITORING"
        return jsonify({
            "status": status, "mode": STATE["mode"], "iface": STATE["iface"],
            "uptime": int(now), "pkts": e.pkts, "replies": e.replies,
            "tracked": len(e.bindings), "alert_count": len(e.alerts),
            "bindings": bindings, "alerts": list(reversed(alerts)),
            "live_error": STATE["live_error"],
        })


@app.route("/api/mode", methods=["POST"])
@login_required
def api_mode():
    body = request.get_json(force=True, silent=True) or {}
    mode = body.get("mode", "demo")
    if mode == "demo":
        with LOCK:
            STATE["mode"] = "DEMO (simulated)"
            STATE["engine"] = Engine()
            STATE["started"] = time.time()
        threading.Thread(target=run_demo_loop, daemon=True).start()
        return jsonify({"ok": True, "mode": STATE["mode"]})
    elif mode == "live":
        iface = body.get("iface", "eth0")
        threading.Thread(target=run_live_capture, args=(iface,), daemon=True).start()
        return jsonify({"ok": True, "mode": "starting live capture..."})
    return jsonify({"ok": False, "error": "unknown mode"}), 400


@app.route("/")
@login_required
def index():
    return send_from_directory(app.static_folder, "index.html")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ARP-Shield web dashboard")
    ap.add_argument("--iface", help="start directly in live-capture mode on this interface (needs root + scapy)")
    ap.add_argument("--port", type=int, default=5000)
    a = ap.parse_args()

    if a.iface:
        threading.Thread(target=run_live_capture, args=(a.iface,), daemon=True).start()
    else:
        threading.Thread(target=run_demo_loop, daemon=True).start()

    print(f"ARP-Shield dashboard: http://127.0.0.1:{a.port}")
    app.run(host="0.0.0.0", port=a.port, debug=False, threaded=True)
