#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOL_ECHO="${PROJECT_ROOT}/tools/udp_echo_9100.py"

BIZ_TUN_IFACE="${BIZ_TUN_IFACE:-ogstunb}"
BIZ_GW_IP="${BIZ_GW_IP:-10.45.0.1}"
BIZ_NET_CIDR="${BIZ_NET_CIDR:-10.45.0.0/16}"
BIZ_PORT="${BIZ_PORT:-9100}"

STATE_DIR="${PROJECT_ROOT}/logs/biz_probe_env"
PIDFILE="${STATE_DIR}/udp_echo_${BIZ_PORT}.pid"
LOGFILE="${STATE_DIR}/udp_echo_${BIZ_PORT}.log"

need_sudo=""
if [[ "${EUID}" -ne 0 ]]; then
  need_sudo="sudo"
fi
SUDO_NONINTERACTIVE=""
if [[ -n "${need_sudo}" ]]; then
  # Ensure sudo can run non-interactively (no password prompt).
  if sudo -n true >/dev/null 2>&1; then
    SUDO_NONINTERACTIVE="sudo -n"
  else
    echo "[BIZ-PREP][ERROR] sudo requires password (non-interactive)."
    echo "Please run this script as root, e.g.:"
    echo "  sudo -E /home/xyj/SliceProject/bin/prepare_biz_probe_env.sh"
    exit 10
  fi
fi

usage() {
  echo "Usage:"
  echo "  $0            # prepare (bring up + start echo + healthcheck)"
  echo "  $0 stop       # stop echo using pidfile"
}

stop_echo() {
  if [[ -f "${PIDFILE}" ]]; then
    pid="$(cat "${PIDFILE}" 2>/dev/null || true)"
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      ${need_sudo} kill "${pid}" || true
      sleep 0.2
    fi
    rm -f "${PIDFILE}" || true
    echo "[BIZ-PREP] stopped echo (pid=${pid})"
  else
    echo "[BIZ-PREP] no pidfile; echo may not be running (pidfile=${PIDFILE})"
  fi
}

echo_listening() {
  # Return 0 if UDP port is listened to (any local addr), else 1.
  ss -lunH 2>/dev/null | awk -v port=":${BIZ_PORT}" '$0 ~ port {found=1} END{exit found?0:1}'
}

healthcheck_udp_echo() {
  local ok_cnt=0
  local timeout_cnt=0
  local i
  for i in $(seq 1 3); do
    python3 - <<'PY' "${BIZ_GW_IP}" "${BIZ_PORT}" "${i}"
import socket, sys, time, os
dst_ip=sys.argv[1]
dst_port=int(sys.argv[2])
idx=sys.argv[3]
sock=socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.settimeout(0.6)
payload=f"BIZ|health=1|idx={idx}|ts={time.time():.6f}|".encode()
try:
    sock.sendto(payload,(dst_ip,dst_port))
    data,addr=sock.recvfrom(4096)
    if data==payload:
        print("ok",addr,len(data))
        sys.exit(0)
    else:
        print("recv_mismatch",addr,len(data))
        sys.exit(2)
except Exception as e:
    print("timeout",repr(e))
    sys.exit(1)
finally:
    sock.close()
PY
    if [[ $? -eq 0 ]]; then
      ok_cnt=$((ok_cnt+1))
    else
      timeout_cnt=$((timeout_cnt+1))
    fi
  done
  echo "[BIZ-PREP] healthcheck ok=${ok_cnt} sent=3 timeout=${timeout_cnt}"
  if [[ "${ok_cnt}" -lt 1 ]]; then
    return 1
  fi
  return 0
}

main_prepare() {
  mkdir -p "${STATE_DIR}"

  echo "[BIZ-PREP] iface=${BIZ_TUN_IFACE} gw_ip=${BIZ_GW_IP}/${BIZ_NET_CIDR} port=${BIZ_PORT}"
  echo "[BIZ-PREP] echo tool=${TOOL_ECHO}"

  # 1) iface exists + up
  if ! ip link show dev "${BIZ_TUN_IFACE}" >/dev/null 2>&1; then
    echo "[BIZ-PREP][ERROR] missing interface ${BIZ_TUN_IFACE}"
    exit 2
  fi

  if ! ip link show dev "${BIZ_TUN_IFACE}" | awk 'BEGIN{up=0} /<.*UP.*>/{up=1} END{exit !up}'; then
    echo "[BIZ-PREP] ${BIZ_TUN_IFACE} not UP -> set up"
    ${SUDO_NONINTERACTIVE} ip link set "${BIZ_TUN_IFACE}" up
  else
    echo "[BIZ-PREP] ${BIZ_TUN_IFACE} is UP"
  fi

  # 2) add addr if missing
  if ! ip -o -4 addr show dev "${BIZ_TUN_IFACE}" | awk '{print $4}' | awk -F'/' '{print $1"/"$2}' | awk -v ip="${BIZ_GW_IP}/16" '$0==ip{found=1} END{exit found?0:1}'; then
    echo "[BIZ-PREP] add addr ${BIZ_GW_IP}/16 to ${BIZ_TUN_IFACE}"
    ${SUDO_NONINTERACTIVE} ip addr add "${BIZ_GW_IP}/16" dev "${BIZ_TUN_IFACE}" || true
  else
    echo "[BIZ-PREP] addr ${BIZ_GW_IP}/16 already present on ${BIZ_TUN_IFACE}"
  fi

  # 3) add route if missing
  if ! ip route show "${BIZ_NET_CIDR}" 2>/dev/null | awk -v dev="${BIZ_TUN_IFACE}" 'BEGIN{found=0} /dev/ {if ($0 ~ dev) found=1} END{exit found?0:1}'; then
    echo "[BIZ-PREP] add route ${BIZ_NET_CIDR} dev ${BIZ_TUN_IFACE}"
    ${SUDO_NONINTERACTIVE} ip route add "${BIZ_NET_CIDR}" dev "${BIZ_TUN_IFACE}" || true
  else
    echo "[BIZ-PREP] route ${BIZ_NET_CIDR} via ${BIZ_TUN_IFACE} already present"
  fi

  # 4) reachability check
  echo "[BIZ-PREP] ping ${BIZ_GW_IP} ... "
  if ! ping -c 1 -W 1 "${BIZ_GW_IP}" >/dev/null 2>&1; then
    echo "[BIZ-PREP][ERROR] ping ${BIZ_GW_IP} failed"
    exit 3
  fi

  # 5) echo server
  if echo_listening; then
    echo "[BIZ-PREP] UDP ${BIZ_GW_IP}:${BIZ_PORT} echo seems already listening"
  else
    echo "[BIZ-PREP] start echo -> bind ${BIZ_GW_IP}:${BIZ_PORT}"
    rm -f "${PIDFILE}" || true
    nohup python3 -u "${TOOL_ECHO}" --bind-ip "${BIZ_GW_IP}" --port "${BIZ_PORT}" >> "${LOGFILE}" 2>&1 & echo $! > "${PIDFILE}"
    sleep 0.2
  fi

  # 6) healthcheck
  if ! healthcheck_udp_echo; then
    echo "[BIZ-PREP][ERROR] healthcheck failed"
    exit 4
  fi

  echo "[BIZ-PREP] OK: biz_probe path ready"
}

if [[ "${1:-}" == "stop" ]]; then
  stop_echo
  exit 0
fi

main_prepare

