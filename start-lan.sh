#!/usr/bin/env bash
# 在工作站的门店局域网地址发布 Agent 和 head 相机；VLA 已监听 8001。
set -eu

lan_ip=${COFFEE_LAN_IP:-192.168.31.122}
agent_port=${COFFEE_AGENT_PORT:-18765}
camera=${COFFEE_CAMERA_URL:-http://192.168.0.11:8003}
relay=/usr/lib/systemd/systemd-socket-proxyd
[[ -x "$relay" ]] || relay=/lib/systemd/systemd-socket-proxyd
[[ -x "$relay" ]] || { echo '缺少 systemd-socket-proxyd' >&2; exit 1; }

pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || :; done
    wait || :
}
trap cleanup EXIT
trap 'exit 0' INT TERM HUP

systemd-socket-activate --listen="${lan_ip}:${agent_port}" "$relay" "127.0.0.1:${agent_port}" &
pids+=("$!")
camera=${camera%/}
systemd-socket-activate --listen="${lan_ip}:18763" "$relay" "${camera#http://}" &
pids+=("$!")
wait -n
