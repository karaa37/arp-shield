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
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='%232E74B5' d='M12 2 3 6v6c0 5 4 9 9 10 5-1 9-5 9-10V6z'/%3E%3C/svg%3E">
<style>
  :root{ --navy:#1F4E79; --navy-dark:#163a59; --accent:#2E74B5; --bg:#0b1220; --panel:#121a2b; --border:#223049; --text:#e7edf5; --muted:#8ea0bb; --red:#dc2626; }
  *{box-sizing:border-box} body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:radial-gradient(circle at 50% 0%,var(--navy-dark),var(--bg) 60%);color:var(--text);font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
  .wrap{width:360px}
  .shield{font-size:34px;text-align:center;margin-bottom:6px;animation:float 3s ease-in-out infinite}
  @keyframes float{0%,100%{transform:translateY(0)}50%{transform:translateY(-5px)}}
  .card{background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:32px 34px;box-shadow:0 20px 60px rgba(0,0,0,.4);animation:rise .4s ease}
  @keyframes rise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}
  h1{font-size:19px;margin:0 0 4px;text-align:center}
  p.sub{color:var(--muted);font-size:13px;margin:0 0 22px;text-align:center}
  label{font-size:12.5px;color:var(--muted);display:block;margin-bottom:6px;margin-top:14px}
  input{width:100%;padding:10px 12px;border-radius:8px;border:1px solid var(--border);background:#0f1627;color:var(--text);font-size:14px;transition:border-color .15s ease,box-shadow .15s ease}
  input:focus{outline:none;border-color:var(--accent);box-shadow:0 0 0 3px rgba(46,116,181,.25)}
  button{width:100%;margin-top:22px;padding:11px;border:none;border-radius:8px;background:var(--accent);color:#fff;font-weight:600;font-size:14px;cursor:pointer;transition:filter .12s ease,transform .12s ease}
  button:hover{filter:brightness(1.1)}
  button:active{transform:scale(.98)}
  .err{background:rgba(220,38,38,.12);border:1px solid rgba(220,38,38,.4);color:#f87171;padding:8px 12px;border-radius:8px;font-size:13px;margin-top:16px}
  .newhere{margin-top:16px;border:1px solid var(--border);border-radius:10px;overflow:hidden}
  .newhere summary{cursor:pointer;padding:10px 14px;font-size:12.5px;color:var(--muted);list-style:none;display:flex;align-items:center;gap:6px;user-select:none}
  .newhere summary::-webkit-details-marker{display:none}
  .newhere summary:before{content:'▸';font-size:10px;transition:transform .15s ease}
  .newhere[open] summary:before{transform:rotate(90deg)}
  .newhere summary:hover{color:var(--text)}
  .newhere .body{padding:0 14px 14px;font-size:12.5px;color:var(--muted);line-height:1.6}
  footer.note{text-align:center;color:var(--muted);font-size:11.5px;margin-top:16px}
</style></head><body>
<div class="wrap">
  <div class="shield">🛡️</div>
  <form class="card" method="post">
    <h1>ARP-Shield Control Panel</h1>
    <p class="sub">Sign in to view live spoofing-detection monitoring</p>
    __ERROR_HTML__
    <label>Username</label><input name="username" autofocus required autocomplete="username">
    <label>Password</label><input name="password" type="password" required autocomplete="current-password">
    <button type="submit">Sign in</button>
    <details class="newhere">
      <summary>New here? What is this?</summary>
      <div class="body">
        This is the live dashboard for <b>ARP-Shield</b>, a graduation project that detects ARP-spoofing
        (Man-in-the-Middle) attacks on a network in real time. Signing in opens a control panel where you can
        replay a simulated attack (Demo Mode) or capture real traffic, and watch the detection engine flag it
        as it happens. Don't have the sign-in details? Ask the project owner.
      </div>
    </details>
  </form>
  <footer class="note">ARP-Shield / HRC-Net — University of Ha'il graduation project</footer>
</div>
</body></html>"""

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

    def should_stop(p):
        # lets the Stop button (or switching to Demo mode) interrupt a blocking sniff() call
        return STATE["mode"] != "LIVE"

    try:
        sniff(iface=iface, filter="arp", prn=cb, store=0, stop_filter=should_stop)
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
        if STATE["mode"] == "STOPPED":
            status = "STOPPED"
        else:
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
    elif mode == "stop":
        with LOCK:
            # Setting mode to STOPPED is enough to make the running demo loop
            # return on its own, and to make run_live_capture's stop_filter end
            # the blocking sniff() call — no new thread is started.
            STATE["mode"] = "STOPPED"
            STATE["live_error"] = None
        return jsonify({"ok": True, "mode": STATE["mode"]})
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
