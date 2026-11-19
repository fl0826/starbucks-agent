"""工作站遥操服务的启停和局域网页面转发。"""

import asyncio
import fcntl
import json
import os
import re
import select
import signal
import subprocess
import sys
import time
import urllib.request
from functools import partial
from pathlib import Path

SELF = Path(__file__).resolve()
ROOT = SELF.parent.parent
ORIN = "192.168.0.11"
LAN = os.environ.get("COFFEE_LAN_IP", "192.168.31.122")
PORT = int(os.environ.get("COFFEE_AGENT_PORT", "18765"))
PORTS = {"agent": [("127.0.0.1", PORT)], "lan": [(LAN, PORT), (LAN, 18763)],
         "vla": [("0.0.0.0", 8001)], "camera": [("0.0.0.0", 8003)]}
VLA = ROOT / "services/vla_stub/vla_stub.py"
CAMERA = Path("/home/astribot/camera_bridge.py")
TOPIC = "head=/astribot_camera/head_rgbd/color_compress/compressed"
LOGS = ROOT / "runs/services"
CAM_LOG = Path.home() / ".local/state/starbucks-agent"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def matches(name, pid):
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
            return script == CAMERA and TOPIC in args
        if name == "lan":
            return (script == SELF and args[1:] == ["lan"]) or script == ROOT / "services/lan_pages.py"
        return script in (VLA, ROOT.parent / "starbucks-vla-stub/vla_stub.py")
    except (IndexError, OSError, UnicodeError):
        return False


def owner(name):
    pids = set()
    for host, port in PORTS[name]:
        lines = subprocess.check_output(["ss", "-Hltnp", f"sport = :{port}"], text=True)
        bound = set()
        for row in lines.splitlines():
            addr = row.split()[3].rsplit(":", 1)[0]
            if host == "0.0.0.0" or addr in (host, "*", "0.0.0.0", "[::]"):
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
    port, path = {"agent": (PORT, "api/status"), "vla": (8001, "status"), "camera": (8003, "health")}[name]
    with HTTP.open(f"http://127.0.0.1:{port}/{path}", timeout=2) as response:
        return json.load(response)


def idle(name):
    s = status(name)
    if name == "agent":
        ready = s.get("ok") is True and s.get("running") is False and s.get("stopping") is False
    else:
        ready = s.get("state") == "idle" and s.get("task_status") == "idle"
    if not ready:
        raise RuntimeError(f"{name} 有任务或状态不明，等订单结束后重试。")


def terminate(name, pid):
    fd = os.pidfd_open(pid)
    try:
        if owner(name) != pid:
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
                    first = stamp
                else:
                    if name != "lan":
                        idle(name)
                    break
        except (OSError, ValueError, RuntimeError):
            pass  # 监听 PID、HTTP 状态与第一帧可能先后就绪。
        time.sleep(0.2)
    else:
        raise RuntimeError(f"{name} 未就绪，请查看 {log}")
    if child and child.poll() is not None:
        raise RuntimeError(f"{name} 启动退出，请查看 {log}")
    print(f"{name} {'已启动' if child else '已在运行'}", flush=True)


def camera_command(action):
    subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                    "-o", "ConnectTimeout=4", f"astribot@{ORIN}", f"/usr/bin/python3 - camera-{action}"],
                   input=SELF.read_bytes(), check=True, timeout=35)


def stop():
    pids = {name: owner(name) for name in ("agent", "vla", "lan")}
    for name in ("agent", "vla"):
        if pids[name] is not None:
            idle(name)
    for name, pid in pids.items():
        if pid is not None:
            if name == "vla":
                idle(name)
            terminate(name, pid)
    print("工作站项目服务已停止。", flush=True)
    camera_command("stop")


def start(check=False):
    os.environ.update(COFFEE_CAMERA_URL=f"http://{ORIN}:8003", COFFEE_VLA_URL="http://127.0.0.1:8001",
                      PYTHONUNBUFFERED="1")
    python = ROOT / ".venv/bin/python"
    agent = [str(python) if python.is_file() else "python3", "-m", "starbucks_agent.app",
             "--config", "config/default.yaml", "--port", str(PORT)]
    if check:
        subprocess.run([*agent, "--check"], cwd=ROOT, check=True)
        return
    for name in ("agent", "vla", "lan"):
        if owner(name) is not None and name != "lan":
            idle(name)
    camera_command("start")
    ensure("vla", [sys.executable, "-u", str(VLA), "--host", "0.0.0.0", "--port", "8001"])
    ensure("agent", [*agent, "--teleop"])
    ensure("lan", [sys.executable, str(SELF), "lan"])
    print(f"下单 http://{LAN}:{PORT}/   相机 http://{LAN}:18763/   指令 http://{LAN}:8001/")


async def relay(host, port, reader, writer):
    async def copy(source, target):
        while data := await source.read(65536):
            target.write(data)
            await target.drain()
        if not target.is_closing():
            target.write_eof()

    upstream = None
    try:
        source, upstream = await asyncio.wait_for(asyncio.open_connection(host, port), 5)
        await asyncio.gather(copy(reader, upstream), copy(source, writer))
    except (OSError, asyncio.TimeoutError):
        pass
    finally:
        writer.close()
        if upstream:
            upstream.close()


async def lan_pages():
    async with await asyncio.start_server(partial(relay, "127.0.0.1", PORT), LAN, PORT):
        async with await asyncio.start_server(partial(relay, ORIN, 8003), LAN, 18763) as preview:
            await preview.serve_forever()


def main(args):
    if args == ["lan"]:
        return asyncio.run(lan_pages())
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
                   'export ROS_DOMAIN_ID=25 && exec python3 -u "$1" --host 0.0.0.0 --port 8003 --topic "$2"')
            ensure("camera", ["bash", "-c", cmd, "camera", str(CAMERA), TOPIC])
        elif args == ["camera-stop"]:
            pid = owner("camera")
            if pid is not None:
                terminate("camera", pid)
        else:
            raise ValueError("用法：bash 一键启动.sh [--check] 或 bash 一键停止.sh")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"启停检查：{exc}")
