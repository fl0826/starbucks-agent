"""工作站遥操服务的启停和局域网页面转发。"""

import asyncio
import errno
import fcntl
import ipaddress
import json
import os
import re
import select
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from functools import partial
from pathlib import Path

SELF = Path(__file__).resolve()
ROOT = SELF.parent.parent
ORIN = "192.168.0.11"
LAN = os.environ.get("COFFEE_LAN_IP", "192.168.0.3")
PORT = int(os.environ.get("COFFEE_AGENT_PORT", "18765"))
PREVIEW_PORT = 18763
NAV_PORT = int(os.environ.get("COFFEE_NAV_PORT", "8002"))


def _read_wifi_ssid(iface):
    """读取无线网卡当前连接的 Wi-Fi 名称（SSID），获取失败返回空串。"""
    for cmd in (["iwgetid", iface, "-r"], ["nmcli", "-t", "-f", "DEVICE,STATE,CONNECTION", "dev", "status"]):
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=2).strip()
        except (OSError, subprocess.SubprocessError):
            continue
        if cmd[0] == "iwgetid":
            if out:
                return out
            continue
        for line in out.splitlines():
            parts = line.split(":", 2)
            if len(parts) == 3 and parts[0] == iface and parts[1] == "connected" and parts[2]:
                return parts[2]
    return ""


def detect_wifi_info():
    """自动获取当前无线网卡的全局 IPv4、网段（CIDR）与 Wi-Fi 名称（SSID）。

    默认自动探测 /sys/class/net/*/wireless，切换 Wi-Fi 后无需手动改配置；
    如需固定地址或禁用无线入口，可设置 COFFEE_WIFI_IP=<IP|none>。
    """
    raw = os.environ.get("COFFEE_WIFI_IP", "").strip()
    if raw.lower() in {"none", "off", "0", "false"}:
        return {"ip": "", "cidr": "", "iface": "", "ssid": ""}
    if raw and raw.lower() != "auto":
        return {"ip": raw, "cidr": "", "iface": "", "ssid": ""}
    sys_net = Path("/sys/class/net")
    if not sys_net.is_dir():
        return {"ip": "", "cidr": "", "iface": "", "ssid": ""}
    try:
        ifaces = sorted(p.name for p in sys_net.iterdir() if (p / "wireless").is_dir())
    except OSError:
        return {"ip": "", "cidr": "", "iface": "", "ssid": ""}
    for iface in ifaces:
        try:
            out = subprocess.check_output(
                ["ip", "-4", "-o", "addr", "show", "dev", iface, "scope", "global"],
                text=True, stderr=subprocess.DEVNULL, timeout=3,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        for match in re.finditer(r"\binet\s+((\d+(?:\.\d+){3})/\d+)", out):
            cidr, ip = match.group(1), match.group(2)
            if ip != LAN:
                return {"ip": ip, "cidr": cidr, "iface": iface, "ssid": _read_wifi_ssid(iface)}
    return {"ip": "", "cidr": "", "iface": "", "ssid": ""}


def detect_wifi_ip():
    """返回当前无线网卡的全局 IPv4 地址（未连接或已禁用返回空串）。"""
    return detect_wifi_info()["ip"]


def _wifi_network_hint(info):
    """生成无线同网提醒：标出工作站当前 Wi-Fi 名称，并在 SSH 来源跨网段时告警。"""
    ssid = info.get("ssid") or ""
    cidr = info.get("cidr") or ""
    wifi_desc = f"Wi-Fi「{ssid}」" if ssid else "当前无线网络"
    if cidr:
        wifi_desc += f"（{cidr}）"
    client_tokens = (os.environ.get("SSH_CLIENT") or "").split()
    client_ip = client_tokens[0] if client_tokens else ""
    if client_ip and cidr:
        try:
            client = ipaddress.ip_address(client_ip)
            wifi_net = ipaddress.ip_network(cidr, strict=False)
            lan_net = ipaddress.ip_network(f"{LAN}/24", strict=False)
            if client in wifi_net:
                return f"提示  工作站当前连接 {wifi_desc}，当前访问端（{client_ip}）已在同一无线网段，可直接用无线地址。"
            if client not in lan_net:
                return (f"⚠ 提醒：当前访问端（{client_ip}）与工作站 {wifi_desc} 不在同一网段！"
                        f"无线备用入口需要两端连同一个 Wi-Fi，否则无法打开（有线正常时优先用 {LAN}）。")
        except ValueError:
            pass
    return (f"提示  工作站当前连接 {wifi_desc}；无线仅为备用，访问端需与工作站连同一个 Wi-Fi 才能打开"
            f"（有线正常时优先用 {LAN}）。")


WIFI_INFO = detect_wifi_info()
WIFI = WIFI_INFO["ip"]
PAGE_HOSTS = {"lan": LAN}
if WIFI and WIFI != LAN:
    PAGE_HOSTS["wifi"] = WIFI
PORTS = {"agent": [("127.0.0.1", PORT)],
         **{name: [(host, PORT), (host, PREVIEW_PORT)] for name, host in PAGE_HOSTS.items()},
         "vla": [("0.0.0.0", 8001)], "nav": [("127.0.0.1", NAV_PORT)], "camera": [("0.0.0.0", 8003)]}
VLA = ROOT / "services/vla_stub/vla_stub.py"
NAV = ROOT / "astribot_navigation/tools/astribot_navigation.py"
CAMERA = Path("/home/astribot/camera_bridge.py")
TOPIC = "head=/astribot_camera/head_rgbd/color_compress/compressed"
TORSO_TOPIC = "torso=/astribot_camera/torso_rgbd/color_compress/compressed"
LOGS = ROOT / "runs/services"
CAM_LOG = Path.home() / ".local/state/starbucks-agent"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def matches(name, pid):
    """判断某个 PID 是不是本项目对应的那个服务。

    不是简单看端口，而是核对进程的工作目录、启动参数和脚本路径，
    避免误杀工作站上别人起的同名服务。
    """
    proc = Path("/proc") / str(pid)
    try:
        if proc.stat().st_uid != os.getuid() or not (proc / "exe").resolve(strict=True).name.startswith("python"):
            return False
        cwd = (proc / "cwd").resolve(strict=True)
        args = (proc / "cmdline").read_bytes().decode().rstrip("\0").split("\0")[1:]
        if args[:1] == ["-u"]:
            args = args[1:]
        if name == "agent":
            return cwd == ROOT and args[:2] == ["-m", "starbucks_agent.app"] and "--teleop" in args
        script = (cwd / args[0]).resolve()
        if name == "camera":
            return script == CAMERA and TOPIC in args and TORSO_TOPIC in args
        if name in ("lan", "wifi"):
            return script == SELF and args[1:] == [name]
        if name == "vla":
            return script in (VLA, ROOT.parent / "starbucks-vla-stub/vla_stub.py")
        if name == "nav":
            return script == NAV and "server" in args and str(NAV_PORT) in args
        return False
    except (IndexError, OSError, UnicodeError):
        return False


def _find_proc_pid(name):
    """兜底扫描 /proc 找到本项目对应服务进程（如无线断开等待重连中的 wifi 转发进程）。"""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return None
    for entry in proc_root.iterdir():
        if entry.name.isdigit():
            pid = int(entry.name)
            if pid != os.getpid() and matches(name, pid):
                return pid
    return None


def owner(name):
    """查出该服务当前占着端口的进程号；没起来返回 None。

    如果端口被占但确认不了是本项目的进程，直接报错而不是硬杀。
    """
    if name not in PORTS:
        return _find_proc_pid(name) if name == "wifi" else None
    pids = set()
    for host, port in PORTS[name]:
        lines = subprocess.check_output(["ss", "-Hltnp", f"sport = :{port}"], text=True)
        bound = set()
        for row in lines.splitlines():
            addr = row.split()[3].rsplit(":", 1)[0]
            if (host == "0.0.0.0" and addr in ("*", "0.0.0.0", "[::]")) or (
                host != "0.0.0.0" and addr in (host, "*", "0.0.0.0", "[::]")
            ):
                bound.update(re.findall(r"pid=(\d+)", row) or ["unknown"])
        pids.update(bound or ["absent"])
    if pids == {"absent"}:
        return None
    if len(pids) == 1:
        pid = pids.pop()
        if pid.isdigit() and matches(name, int(pid)):
            return int(pid)
    raise RuntimeError(f"{name} 监听地址被占用，无法确认属于本项目。")


def status(name):
    """读该服务的健康状态；只读，不触发任何动作。"""
    port, path = {
        "agent": (PORT, "api/status"),
        "vla": (8001, "status"),
        "nav": (NAV_PORT, "status"),
        "camera": (8003, "health"),
    }[name]
    with HTTP.open(f"http://127.0.0.1:{port}/{path}", timeout=2) as response:
        return json.load(response)


def idle(name, *, allow_error=False):
    """确认该服务当前空闲；有任务在跑就拒绝停机，避免打断一杯咖啡或底盘移动。"""
    s = status(name)
    if name == "agent":
        ready = s.get("ok") is True and s.get("running") is False and s.get("stopping") is False
    elif name == "nav":
        state = s.get("state")
        ready = state in ("ready", "idle") or (allow_error and state == "error")
    else:
        ready = s.get("state") == "idle" and s.get("task_status") == "idle"
    if not ready:
        raise RuntimeError(f"{name} 有任务或状态不明，等当前动作结束后重试。")


def terminate(name, pid):
    """停止一个服务进程，并在 4 秒内确认它真的退出了。

    不同服务用的信号不同：Agent 用 SIGUSR1（由订单锁决定能否退出），
    相机桥接用 SIGINT（让 ROS 前台循环收尾），其余用 SIGTERM。
    """
    fd = os.pidfd_open(pid)
    try:
        if owner(name) != pid and not (name == "wifi" and _find_proc_pid("wifi") == pid):
            raise RuntimeError(f"{name} 的进程已变化，请重试。")
        # ROS 桥接在前台以 Ctrl+C 退出其 HTTP 循环。
        sig = signal.SIGINT if name == "camera" else signal.SIGTERM
        if name == "agent":
            sig = signal.SIGUSR1  # Agent 用订单锁决定能否退出。
            mask = re.search(r"^SigCgt:\s*(\w+)", Path(f"/proc/{pid}/status").read_text(), re.M)
            if not mask or not int(mask[1], 16) & (1 << (sig - 1)):
                raise RuntimeError("旧 Agent 未启用空闲退出，订单结束后请在原终端按 Ctrl+C。")
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        signal.pidfd_send_signal(fd, sig)
        if not poll.poll(4000):
            raise RuntimeError(f"{name} 仍在运行，后续服务继续运行。")
    finally:
        os.close(fd)
    print(f"{name} 已停止", flush=True)


def ensure(name, cmd):
    """确保某个服务在跑：没跑就启动，然后等到它真正就绪。

    相机服务额外要求「时间戳在前进」，因为进程起来不等于有画面；
    其它服务只要求端口监听 + 状态接口返回空闲。
    """
    pid = owner(name)
    child = None
    log = (CAM_LOG if name == "camera" else LOGS) / f"{name}.log"
    if pid is None:
        with log.open("ab") as out:
            child = subprocess.Popen(cmd, cwd=CAMERA.parent if name == "camera" else ROOT,
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL if name == "camera" else out,
                                     stderr=out, start_new_session=True)
    first = None
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if child and child.poll() is not None:
            break
        try:
            if owner(name) == (child.pid if child else pid):
                if name == "camera":
                    head = status(name).get("cameras", {}).get("head", {})
                    stamp = head.get("timestamp_ms") if head.get("ok") is True else None
                    if first is not None and stamp and stamp > first:
                        break
                    if first is None and stamp:
                        first = stamp
                else:
                    if name not in PAGE_HOSTS:
                        idle(name)
                    break
        except (OSError, ValueError, RuntimeError):
            pass  # 监听 PID、HTTP 状态与第一帧可能先后就绪。
        time.sleep(0.2)
    else:
        if child and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=3)
            except (ProcessLookupError, subprocess.TimeoutExpired, OSError):
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except OSError:
                    pass
        raise RuntimeError(f"{name} 未就绪，请查看 {log}")
    if child and child.poll() is not None:
        raise RuntimeError(f"{name} 启动退出，请查看 {log}")
    print(f"{name} {'已启动' if child else '已在运行'}", flush=True)


def camera_command(action):
    """通过 SSH 到 Orin 上启停相机桥接。

    把本脚本本身作为 stdin 推过去执行，这样 Orin 上不用单独维护一份代码。
    """
    subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                    "-o", "ConnectTimeout=4", f"astribot@{ORIN}", f"/usr/bin/python3 - camera-{action}"],
                   input=SELF.read_bytes(), check=True, timeout=35)


def idle_workstation_services(*, allow_nav_error=False):
    """一次性收集各服务进程号，并确认 Agent、VLA 和底盘导航都不忙。"""
    pids = {name: owner(name) for name in ("agent", "vla", "nav", "lan", "wifi")}
    if pids["wifi"] is None:
        pids["wifi"] = _find_proc_pid("wifi")
    for name in ("agent", "vla", "nav"):
        if pids[name] is not None:
            idle(name, allow_error=(allow_nav_error and name == "nav"))
    return pids


def stop():
    """停掉工作站上的本项目服务，并让 Orin 停掉相机桥接。"""
    for name, pid in idle_workstation_services(allow_nav_error=True).items():
        if pid is not None:
            if name in ("vla", "nav"):
                idle(name, allow_error=(name == "nav"))
            terminate(name, pid)
    print("工作站项目服务已停止。", flush=True)
    camera_command("stop")


def start(check=False):
    """启动整套环境：相机 → VLA stub → 底盘导航(8002) → Agent → 局域网页面。

    --check 只跑 Agent 的只读启动检查，不真正起服务。
    """
    os.environ.setdefault("COFFEE_CAMERA_URL", f"http://{ORIN}:8003")
    os.environ.setdefault("COFFEE_VLA_URL", "http://127.0.0.1:8001")
    os.environ.setdefault("COFFEE_NAV_URL", f"http://127.0.0.1:{NAV_PORT}")
    os.environ["PYTHONUNBUFFERED"] = "1"
    python = ROOT / ".venv/bin/python"
    py = str(python) if python.is_file() else "python3"
    agent = [py, "-m", "starbucks_agent.app",
             "--config", "config/default.yaml", "--port", str(PORT)]
    if check:
        subprocess.run([*agent, "--check"], cwd=ROOT, check=True)
        return
    idle_workstation_services()
    camera_command("start")
    ensure("vla", [sys.executable, "-u", str(VLA), "--host", "0.0.0.0", "--port", "8001"])
    nav_backend = os.environ.get("COFFEE_NAV_BACKEND", "ros2-ssh").strip() or "ros2-ssh"
    nav_pid = owner("nav")
    if nav_pid is not None:
        nav_args = (Path("/proc") / str(nav_pid) / "cmdline").read_bytes().decode().rstrip("\0").split("\0")[1:]
        if nav_backend not in nav_args:
            raise RuntimeError(f"nav 正在以其它后端运行（期望 {nav_backend}），请先执行 bash stop.sh 再切换。")
    nav_cmd = [py, "-u", str(NAV), "--backend", nav_backend, "--orin-host", ORIN]
    if nav_backend != "dry-run":
        nav_cmd.extend(["--enable-motion", "--confirm-motion", "MOVE"])
    nav_cmd.extend(["server", "--host", "127.0.0.1", "--port", str(NAV_PORT)])
    ensure("nav", nav_cmd)
    ensure("agent", [*agent, "--teleop"])
    start_pages()


def start_pages():
    """在有线/无线网卡上各起一个转发页；无线网卡未连接时跳过并提示。"""
    for name, host in PAGE_HOSTS.items():
        if name == "wifi":
            try:
                with socket.socket() as probe:
                    probe.bind((host, 0))
            except OSError as exc:
                if exc.errno != errno.EADDRNOTAVAIL:
                    raise
                print(f"无线地址 {host} 未连接，跳过无线入口。")
                continue
            # 若旧 wifi 转发仍绑在更换前的旧 IP 上，先平滑停掉再按新 IP 拉起。
            if owner("wifi") is None:
                stale = _find_proc_pid("wifi")
                if stale is not None:
                    terminate("wifi", stale)
        ensure(name, [sys.executable, str(SELF), name])
        label = "无线" if name == "wifi" else "有线"
        print(f"{label}  控制台 http://{host}:{PORT}/   相机备用 http://{host}:{PREVIEW_PORT}/")
        if name == "wifi":
            print(_wifi_network_hint(WIFI_INFO))
    if "wifi" not in PAGE_HOSTS:
        stale = _find_proc_pid("wifi")
        if stale is not None:
            terminate("wifi", stale)
        print("未检测到已连接的无线 IPv4，跳过无线入口。")


async def relay(host, port, reader, writer):
    """把一条 TCP 连接双向转发到目标地址，用于给局域网暴露本机服务。"""
    async def copy(source, target):
        """单向搬运数据；读到结尾就半关闭对端。"""
        while data := await source.read(65536):
            target.write(data)
            await target.drain()
        if not target.is_closing() and target.can_write_eof():
            target.write_eof()

    upstream = None
    tasks = ()
    try:
        source, upstream = await asyncio.wait_for(asyncio.open_connection(host, port), 5)
        tasks = (asyncio.create_task(copy(reader, upstream)), asyncio.create_task(copy(source, writer)))
        _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        for task in pending:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    except (OSError, asyncio.TimeoutError):
        pass
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        writer.close()
        if upstream:
            upstream.close()


async def lan_pages(host):
    """在指定有线网卡地址上同时转发控制台和相机备用预览页。"""
    async with await asyncio.start_server(partial(relay, "127.0.0.1", PORT), host, PORT):
        async with await asyncio.start_server(partial(relay, ORIN, 8003), host, PREVIEW_PORT) as preview:
            await preview.serve_forever()


async def wifi_pages(initial_host):
    """动态跟踪无线网卡 IPv4：切换 Wi-Fi 或 DHCP 变更时自动重绑转发端口。"""
    raw = os.environ.get("COFFEE_WIFI_IP", "").strip()
    auto = raw.lower() in {"", "auto"}
    current = initial_host
    current_ssid = WIFI_INFO.get("ssid", "") if initial_host == WIFI else ""
    servers = []
    active_relays = set()

    def track_relay(host, port):
        async def _handle(reader, writer):
            task = asyncio.current_task()
            if task is not None:
                active_relays.add(task)
            try:
                await relay(host, port, reader, writer)
            finally:
                if task is not None:
                    active_relays.discard(task)
        return _handle

    async def close_servers():
        for srv in servers:
            srv.close()
        for task in list(active_relays):
            task.cancel()
        if active_relays:
            await asyncio.gather(*list(active_relays), return_exceptions=True)
            active_relays.clear()
        for srv in servers:
            await srv.wait_closed()
        servers.clear()

    async def bind_host(host):
        await close_servers()
        if not host or host == LAN:
            return
        s1 = await asyncio.start_server(track_relay("127.0.0.1", PORT), host, PORT)
        try:
            s2 = await asyncio.start_server(track_relay(ORIN, 8003), host, PREVIEW_PORT)
        except Exception:
            s1.close()
            await s1.wait_closed()
            raise
        servers.extend((s1, s2))

    try:
        await bind_host(current)
        if not auto:
            await asyncio.Future()
        while True:
            await asyncio.sleep(5)
            latest_info = await asyncio.to_thread(detect_wifi_info)
            latest = latest_info["ip"]
            latest_ssid = latest_info["ssid"]
            if latest == current and (not current or servers):
                if current and latest_ssid and latest_ssid != current_ssid:
                    current_ssid = latest_ssid
                    print(f"无线 Wi-Fi 已切换至「{current_ssid}」（{latest_info['cidr'] or current}），访问端需连同一 Wi-Fi。",
                          flush=True)
                continue
            try:
                await bind_host(latest)
                current, current_ssid = latest, latest_ssid
                if current:
                    tag = f" [Wi-Fi: {current_ssid}]" if current_ssid else ""
                    print(f"无线地址已自动更新{tag}：控制台 http://{current}:{PORT}/   相机备用 http://{current}:{PREVIEW_PORT}/（访问端需连同一 Wi-Fi）",
                          flush=True)
                else:
                    print("无线网络已断开，等待重新连接后自动恢复无线入口。", flush=True)
            except OSError:
                current = ""  # 无线刚切换尚未就绪，下一轮继续重试。
    finally:
        await close_servers()


def main(args):
    """命令行分发：start / stop / camera-start / camera-stop，或充当某个网卡的转发页。

    用文件锁保证同一时刻只有一个启停命令在执行，避免两个终端互相打断。
    """
    if args == ["lan"]:
        return asyncio.run(lan_pages(LAN))
    if args == ["wifi"]:
        return asyncio.run(wifi_pages(PAGE_HOSTS.get("wifi") or WIFI))
    folder = CAM_LOG if args in (["camera-start"], ["camera-stop"]) else LOGS
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "control.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("另一个启停命令正在执行。") from None
        if args in (["start"], ["start", "--check"]):
            start(check="--check" in args)
        elif args == ["stop"]:
            stop()
        elif args == ["camera-start"]:
            cmd = ('source /opt/astribot_ros/middle_ware/setup.bash && source /opt/astribot_ros/software/setup.bash && '
                   'export ROS_DOMAIN_ID=25 && exec python3 -u "$1" --host 0.0.0.0 --port 8003 --topic "$2" --topic "$3"')
            ensure("camera", ["bash", "-c", cmd, "camera", str(CAMERA), TOPIC, TORSO_TOPIC])
        elif args == ["camera-stop"]:
            pid = owner("camera")
            if pid is not None:
                terminate("camera", pid)
        else:
            raise ValueError("用法：bash start.sh [--check] 或 bash stop.sh")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"启停检查：{exc}")
