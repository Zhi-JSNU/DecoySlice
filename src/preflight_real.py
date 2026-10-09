from __future__ import annotations

import os
import re
import socket
import subprocess
import urllib.request
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple


def _run(cmd: str) -> Tuple[int, str]:
    p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    out = (p.stdout or "") + (p.stderr or "")
    return p.returncode, out.strip()


def _http_ok(url: str, timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def _list_ue_ips() -> List[str]:
    rc, out = _run("ip -o -4 addr show | awk '{print $2,$4}'")
    if rc != 0:
        return []
    ips = []
    for ln in out.splitlines():
        parts = ln.strip().split()
        if len(parts) != 2:
            continue
        dev, cidr = parts
        if "uesimtun" not in dev:
            continue
        ip = cidr.split("/")[0]
        if re.match(r"^\\d+\\.\\d+\\.\\d+\\.\\d+$", ip):
            ips.append(ip)
    return sorted(set(ips))


def _udp_listening_local(port: int) -> bool:
    # 检查本机 UDP 端口监听（例如 19000）
    rc, out = _run(f"ss -lunp | awk '{{print $5,$0}}' | grep -E ':{port}\\b' || true")
    return bool(out.strip())


def _udp_listening_netns(netns: str, port: int) -> bool:
    # 检查 netns srv 内 UDP 端口监听（例如 9000）
    rc, out = _run(f"ip netns exec {netns} ss -lunp | awk '{{print $5,$0}}' | grep -E ':{port}\\b' || true")
    return bool(out.strip())


def _iface_up(iface: str) -> bool:
    rc, out = _run(f"ip link show dev {iface} 2>/dev/null | head -n 1")
    return rc == 0 and ("UP" in out)


def _tc_exists() -> bool:
    rc, _ = _run("command -v tc >/dev/null 2>&1")
    return rc == 0


def _iptables_backend() -> str:
    # 返回 nft / legacy / unknown
    rc, out = _run("iptables -V 2>/dev/null || true")
    if "nf_tables" in out:
        return "nft"
    if "legacy" in out:
        return "legacy"
    return "unknown"


def _nft_exists() -> bool:
    rc, _ = _run("command -v nft >/dev/null 2>&1")
    return rc == 0


def _iptables_bin_exists(bin_name: str) -> bool:
    rc, _ = _run(f"command -v {bin_name} >/dev/null 2>&1")
    return rc == 0


def _check_nat_chain(bin_name: str, chain: str) -> bool:
    rc, out = _run(f"{bin_name} -t nat -S {chain} 2>/dev/null || true")
    return bool(out.strip())


def preflight(cfg_raw: Dict[str, Any]) -> Dict[str, Any]:
    """
    返回:
      {
        "ok": bool,
        "items": [{"name":..., "ok":bool, "detail":...}, ...]
      }
    """
    integ = cfg_raw.get("integration", {})
    pf = integ.get("preflight", {})

    require_root = bool(pf.get("require_root", True))
    want_backend = str(pf.get("iptables_backend", "nft")).strip()
    netns = str(pf.get("srv_netns", "srv")).strip()
    srv_port = int(pf.get("srv_listen_udp_port", 9000))
    honeypot_port = int(pf.get("local_honeypot_port", 19000))
    expected_ue = int(pf.get("expected_ue_count", 30))
    ue_prefix = str(pf.get("ue_ip_prefix", "")).strip()

    net = integ.get("net", {})
    tun_b = str(net.get("tun_business", "ogstunb"))
    tun_c = str(net.get("tun_control", "ogstunc"))
    tun_h = str(net.get("tun_honeynet", "ogstunh"))

    act = integ.get("actuation", {})
    ipt_bin = str(act.get("ipt_bin", "iptables-nft"))
    # 真实环境的 ingress 重定向默认走 PREROUTING。
    redirect_chain = str(act.get("redirect_chain", "PREROUTING"))

    open5gs = integ.get("open5gs", {})
    upf_url = str(open5gs.get("upf_metrics_url", ""))
    smf_url = str(open5gs.get("smf_metrics_url", ""))
    amf_url = str(open5gs.get("amf_metrics_url", ""))

    items = []

    # root
    if require_root:
        items.append({
            "name": "root权限",
            "ok": (os.geteuid() == 0),
            "detail": f"euid={os.geteuid()}"
        })

    # tc
    items.append({"name": "tc命令存在", "ok": _tc_exists(), "detail": ""})

    # nft/iptables backend
    backend = _iptables_backend()
    items.append({"name": "iptables后端", "ok": (backend == want_backend), "detail": f"want={want_backend}, got={backend}"})
    items.append({"name": "nft命令存在(用于nft后端)", "ok": (_nft_exists() if want_backend == "nft" else True), "detail": ""})
    items.append({"name": f"{ipt_bin}存在", "ok": _iptables_bin_exists(ipt_bin), "detail": ""})

    # nat hook 可读性检查
    # - nft 后端: 实际安装规则是走 `nft add table/chain ...`，不依赖 iptables 的链文本。
    # - legacy 后端: 才检查 iptables nat 链是否可读。
    if want_backend == "legacy":
        items.append({"name": f"nat/{redirect_chain}链可读", "ok": _check_nat_chain(ipt_bin, redirect_chain), "detail": ""})
    else:
        items.append({"name": f"nft nat hook ({redirect_chain}) 可用", "ok": _nft_exists(), "detail": "using nft backend"})

    # interfaces UP
    items.append({"name": f"iface {tun_b} UP", "ok": _iface_up(tun_b), "detail": ""})
    items.append({"name": f"iface {tun_c} UP", "ok": _iface_up(tun_c), "detail": ""})
    items.append({"name": f"iface {tun_h} UP", "ok": _iface_up(tun_h), "detail": ""})

    # UE IPs count
    ue_ips = _list_ue_ips()
    ok_cnt = (len(ue_ips) >= expected_ue)
    detail = f"found={len(ue_ips)}, expected>={expected_ue}"
    if ue_prefix:
        pref_ok = any(ip.startswith(ue_prefix) for ip in ue_ips)
        ok_cnt = ok_cnt and pref_ok
        detail += f", prefix='{ue_prefix}' ok={pref_ok}"
    items.append({"name": "UE数量与前缀", "ok": ok_cnt, "detail": detail})

    # ports listening
    items.append({"name": f"netns {netns} UDP:{srv_port}监听", "ok": _udp_listening_netns(netns, srv_port), "detail": ""})
    items.append({"name": f"本机 UDP:{honeypot_port}监听(可选)", "ok": True, "detail": "运行时脚本会启动/或你可手动 socat 监听"})

    # metrics endpoints
    if upf_url:
        items.append({"name": "UPF metrics可访问", "ok": _http_ok(upf_url, 1.0), "detail": upf_url})
    if smf_url:
        items.append({"name": "SMF metrics可访问", "ok": _http_ok(smf_url, 1.0), "detail": smf_url})
    if amf_url:
        items.append({"name": "AMF metrics可访问", "ok": _http_ok(amf_url, 1.0), "detail": amf_url})

    ok = all(x["ok"] for x in items)
    return {"ok": ok, "items": items, "ue_ips": ue_ips}




