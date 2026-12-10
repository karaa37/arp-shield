#!/usr/bin/env python3
"""ARP-Shield CLI dashboard (prototype).

Rule-based detection shown in a two-part terminal UI: a status banner on top and a live alert log below.
  * IP-MAC mismatch : a known IP suddenly answers with a different MAC address.
  * ARP reply surge : one MAC sends too many ARP replies inside a sliding time window.

Modes
  python3 arp_shield_cli.py --demo            animated demo with simulated ARP events (no network needed)
  python3 arp_shield_cli.py --snapshot 40     print one frame of the demo at t=40 s and exit
  sudo python3 arp_shield_cli.py --iface eth0 live capture with Scapy (needs: pip install scapy)

Only the Python standard library is used for the UI and the detection logic.
"""
import argparse, collections, datetime, os, random, sys, threading, time
if os.name == 'nt':
    os.system('')  # enable ANSI colours in the Windows console

R, B, DIM = "\x1b[0m", "\x1b[1m", "\x1b[2m"
FG = {"red": "\x1b[91m", "green": "\x1b[92m", "yellow": "\x1b[93m", "cyan": "\x1b[96m", "white": "\x1b[97m", "grey": "\x1b[90m"}
BG = {"red": "\x1b[41m", "green": "\x1b[42m", "cyan": "\x1b[46m"}
W = 86  # frame width


def c(txt, fg=None, bold=False, bg=None):
    return (B if bold else "") + (BG[bg] if bg else "") + (FG[fg] if fg else "") + str(txt) + R


def vlen(s):  # visible length (strip ANSI)
    n, esc = 0, False
    for ch in s:
        if ch == "\x1b": esc = True
        elif esc and ch == "m": esc = False
        elif not esc: n += 1
    return n


def pad(s, n): return s + " " * max(0, n - vlen(s))


class Engine:
    """Detection logic: binding table + sliding-window surge counter."""

    def __init__(self, window=10.0, surge_threshold=12, cooldown=10.0):
        self.window, self.thr, self.cool = window, surge_threshold, cooldown
        self.bindings = {}                                  # ip -> {mac, status, suspect, last}
        self.recent = collections.defaultdict(collections.deque)  # mac -> reply timestamps
        self.last_alert = {}
        self.alerts, self.pkts, self.replies = [], 0, 0

    def _alert(self, t, kind, msg):
        key = (kind, msg.split()[0])
        if t - self.last_alert.get(key, -1e9) < self.cool:      # alert rate limiting
            return
        self.last_alert[key] = t
        self.alerts.append((t, kind, msg))

    def handle(self, t, ip, mac, op):
        self.pkts += 1
        if op != 2:                                         # only ARP replies are checked
            return
        self.replies += 1
        b = self.bindings.get(ip)
        if b is None:
            self.bindings[ip] = {"mac": mac, "status": "SAFE", "suspect": "", "last": t}
        elif b["mac"] != mac:
            b["status"], b["suspect"], b["last"] = "MISMATCH", mac, t
            self._alert(t, "MISMATCH", f"{ip} was {b['mac']} now {mac}")
        else:
            b["last"] = t
        dq = self.recent[mac]
        dq.append(t)
        while dq and t - dq[0] > self.window:
            dq.popleft()
        if len(dq) >= self.thr:
            self._alert(t, "SURGE", f"{mac} sent {len(dq)} ARP replies in {self.window:.0f}s")


def render(e, now, started, iface, mode, max_alerts=8):
    up = int(now - started)
    n_bad = sum(1 for b in e.bindings.values() if b["status"] != "SAFE")
    state = c(" ALERT ", "white", True, "red") if n_bad or e.alerts and now - e.alerts[-1][0] < 15 else c(" MONITORING ", "white", True, "green")
    line = "═" * (W - 2)
    out = [c("╔" + line + "╗", "cyan")]
    title = c("ARP-SHIELD", "white", True) + c("  ARP spoofing monitor", "grey") + c(f"   mode: {mode}", "yellow")
    out.append(c("║", "cyan") + pad(" " + title, W - 2) + c("║", "cyan"))
    s1 = f" Status {state}  iface {c(iface, 'cyan')}  uptime {up // 60:02d}:{up % 60:02d}"
    s2 = (f" Packets {c(e.pkts, 'white', True)}   ARP replies {c(e.replies, 'white', True)}   "
          f"Tracked IPs {c(len(e.bindings), 'white', True)}   Alerts {c(len(e.alerts), 'red' if e.alerts else 'green', True)}")
    for s in (s1, s2): out.append(c("║", "cyan") + pad(s, W - 2) + c("║", "cyan"))
    out.append(c("╠" + line + "╣", "cyan"))
    hdr = f" {'IP ADDRESS':<16}{'TRUSTED MAC':<20}{'STATUS':<12}{'SUSPECT MAC':<20}{'LAST SEEN':>9}"
    out.append(c("║", "cyan") + pad(c(hdr, "grey", True), W - 2) + c("║", "cyan"))
    for ip in sorted(e.bindings, key=lambda x: tuple(int(p) for p in x.split("."))):
        b = e.bindings[ip]
        st = c("SAFE", "green", True) if b["status"] == "SAFE" else c("MISMATCH!", "red", True)
        row = f" {ip:<16}{b['mac']:<20}{pad(st, 12)}{(b['suspect'] or '-'):<20}{int(now - b['last']):>7}s "
        out.append(c("║", "cyan") + pad(row, W - 2) + c("║", "cyan"))
    out.append(c("╠" + line + "╣", "cyan"))
    out.append(c("║", "cyan") + pad(c(" ALERT LOG", "grey", True), W - 2) + c("║", "cyan"))
    shown = e.alerts[-max_alerts:]
    for i in range(max_alerts):
        if i < len(shown):
            t, kind, msg = shown[i]
            ts = f"{int(t) // 60:02d}:{int(t) % 60:02d}"
            tag = c(f"[{kind}]", "red" if kind == "MISMATCH" else "yellow", True)
            row = f" {c(ts, 'grey')} {pad(tag, 11)} {msg}"
        else:
            row = ""
        out.append(c("║", "cyan") + pad(row, W - 2) + c("║", "cyan"))
    out.append(c("╚" + line + "╝", "cyan"))
    out.append(c(" Ctrl+C to stop   |   rules: IP-MAC binding check + ARP reply surge (sliding window)", "grey"))
    return "\n".join(out)


# ------------------------------------------------------------------ simulated traffic (demo)
HOSTS = {"172.20.10.1": "aa:bb:cc:11:22:33", "172.20.10.15": "ee:ff:11:22:33:44",
         "172.20.10.20": "02:42:ac:14:0a:14", "172.20.10.22": "02:42:ac:14:0a:16"}
ATTACKER = "ff:11:22:33:44:55"


def demo_events():
    rnd = random.Random(7); ev = []
    t = 0.5
    while t < 120:                                           # normal background ARP replies
        ip = rnd.choice(list(HOSTS)); ev.append((t, ip, HOSTS[ip], 2)); ev.append((t + 0.1, ip, HOSTS[ip], 1)); t += rnd.uniform(1.0, 2.5)
    ev.append((22.0, "172.20.10.1", ATTACKER, 2))            # attacker claims the gateway IP
    for i in range(20):                                      # burst of forged replies
        ev.append((30 + i * 0.4, "172.20.10.1" if i % 2 == 0 else "172.20.10.15", ATTACKER, 2))
    return sorted(ev)


def run_demo(speed, snapshot=None):
    e, ev = Engine(), demo_events()
    if snapshot is not None:
        for t, ip, mac, op in ev:
            if t <= snapshot: e.handle(t, ip, mac, op)
        print(render(e, snapshot, 0, "eth0", "DEMO (simulated)")); return
    start = time.time(); i = 0
    try:
        while True:
            now = (time.time() - start) * speed
            while i < len(ev) and ev[i][0] <= now:
                e.handle(*ev[i]); i += 1
            sys.stdout.write("\x1b[H\x1b[2J" + render(e, now, 0, "eth0", "DEMO (simulated)") + "\n"); sys.stdout.flush()
            time.sleep(0.3)
            if i >= len(ev) and now > ev[-1][0] + 15: break
    except KeyboardInterrupt:
        pass


def run_live(iface):
    try:
        from scapy.all import sniff, ARP
    except ImportError:
        sys.exit("Live mode needs Scapy: pip install scapy")
    try:
        from scapy.all import conf
        if str(iface).isdigit():
            iface = conf.ifaces.dev_from_index(int(iface))          # e.g. --iface 13
        else:
            m = [i for i in conf.ifaces.values() if iface.lower() in (str(i.name) + " " + str(i.description)).lower()]
            iface = m[0] if m else iface
    except Exception:
        pass
    e, start = Engine(), time.time()
    def cb(p):
        if p.haslayer(ARP): e.handle(time.time() - start, p[ARP].psrc, p[ARP].hwsrc.lower(), p[ARP].op)
    threading.Thread(target=lambda: sniff(iface=iface, filter="arp", prn=cb, store=0), daemon=True).start()
    try:
        while True:
            now = time.time() - start
            sys.stdout.write("\x1b[H\x1b[2J" + render(e, now, 0, str(getattr(iface, "description", iface)) or str(iface), "LIVE") + "\n"); sys.stdout.flush(); time.sleep(0.5)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ARP-Shield CLI dashboard (prototype)")
    ap.add_argument("--demo", action="store_true"); ap.add_argument("--speed", type=float, default=2.0, help="demo speed-up factor")
    ap.add_argument("--snapshot", type=float, help="print one demo frame at this time (s) and exit")
    ap.add_argument("--iface", help="live capture interface (needs root + scapy)")
    ap.add_argument("--list", action="store_true", help="list capture interfaces (needs scapy) and exit")
    a = ap.parse_args()
    if a.list:
        from scapy.all import conf; print(conf.ifaces)
    elif a.snapshot is not None: run_demo(1, a.snapshot)
    elif a.demo: run_demo(a.speed)
    elif a.iface: run_live(a.iface)
    else: ap.print_help()
