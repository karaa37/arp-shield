# ARP-Shield / HRC-Net

Real-time ARP spoofing detection system — graduation project, University of Ha'il,
Department of Information Security.

**Supervisor:** Dr. Sam Pradeep Raj Thangavel
**Team:** Khalid Theyab Alharbi (202102637) · Mousa Omar Alshammari (202103561)

## What this is

A lightweight detection engine that watches ARP traffic for two attack patterns:
- **Binding-consistency check** — flags when a known IP suddenly answers from a different MAC address.
- **Reply-surge check** — flags when one MAC sends an abnormally high rate of ARP replies in a short window.

Validated against real forged ARP traffic in a VirtualBox lab (see the graduation report,
Chapter 14, for measured results — not simulated numbers).

Extended with **HRC-Net**, a hybrid rule + CNN detector evaluated on the public IoTID20
benchmark (see the accompanying research paper, submitted to JISCR).

## Files

| File | What it is |
|---|---|
| `arp_shield_cli.py` | Core detection engine (`Engine` class) + terminal dashboard |
| `app.py` | Flask web server wrapping the same engine, with login-protected web dashboard |
| `static/index.html` | Web dashboard front end |
| `index.html` (root) | Standalone JS demo (no backend), published on GitHub Pages |
| `requirements.txt`, `Procfile` | Deployment files for Render |

## Run it yourself

```bash
pip install -r requirements.txt
python3 app.py              # demo mode, opens http://127.0.0.1:5000
sudo python3 app.py --iface eth0   # live capture (needs root + scapy)
```

Or try the CLI directly:
```bash
python3 arp_shield_cli.py --demo
```

## Live deployments

- **Demo (no login):** https://karaa37.github.io/arp-shield/
- **Full app (login required):** deployed on Render
