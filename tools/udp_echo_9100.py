#!/usr/bin/env python3
from __future__ import annotations

import argparse
import signal
import socket
import sys
import threading
from typing import Tuple


stop_event = threading.Event()


def _handle_sig(*_args) -> None:
    stop_event.set()


def main() -> None:
    ap = argparse.ArgumentParser(description="Minimal UDP echo server")
    ap.add_argument("--bind-ip", required=True, help="IPv4 address to bind")
    ap.add_argument("--port", type=int, default=9100, help="UDP port")
    ap.add_argument("--buf", type=int, default=4096, help="Recv buffer size")
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    addr: Tuple[str, int] = (args.bind_ip, int(args.port))
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(addr)
    s.settimeout(0.5)

    print(f"[BIZ-ECHO] listening udp on {addr[0]}:{addr[1]}", flush=True)

    while not stop_event.is_set():
        try:
            data, peer = s.recvfrom(args.buf)
        except socket.timeout:
            continue
        except Exception as e:
            print(f"[BIZ-ECHO][ERR] recv failed: {repr(e)}", flush=True)
            continue
        if not data:
            continue
        try:
            s.sendto(data, peer)
        except Exception as e:
            print(f"[BIZ-ECHO][ERR] send failed: {repr(e)}", flush=True)

    try:
        s.close()
    except Exception:
        pass
    print("[BIZ-ECHO] stopped", flush=True)


if __name__ == "__main__":
    main()

