"""在 Orin 上订阅 ROS 2 压缩图像，通过 HTTP 提供最新相机帧。"""

from __future__ import annotations

import argparse
import base64
import html as html_lib
import json
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage


DEFAULT_TOPICS: dict[str, str] = {
    "head": "/astribot_camera/head_rgbd/color_compress/compressed",
    "stereo": "/astribot_camera/head_stereo/color_compress/compressed",
    "torso": "/astribot_camera/torso_rgbd/color_compress/compressed",
}


class CameraNode(Node):
    """订阅 ROS 2 压缩图像，只保留每一路的最新一帧。

    不缓存历史帧——Agent 需要历史时会自己多次来取，
    这样桥接服务的内存占用是恒定的。
    """

    def __init__(self, topics: dict[str, str]) -> None:
        """topics 是「视角名 → ROS 话题」的映射，如 head / left_wrist。"""
        super().__init__("starbucks_camera_bridge")
        self._lock = threading.Lock()
        self._frames: dict[str, tuple[bytes, str, int]] = {}
        self._topics = dict(topics)
        for name, topic in self._topics.items():
            self.create_subscription(
                CompressedImage,
                topic,
                lambda msg, n=name: self._on_image(n, msg),
                10,
            )

    def _on_image(self, name: str, msg: CompressedImage) -> None:
        """收到一帧就覆盖该视角的缓存，并打上本机时间戳。

        时间戳是给 Agent 判断"是不是新帧"用的，避免把同一张图重复送去识别。
        """
        raw = bytes(msg.data)
        if not raw:
            return
        fmt_raw = str(msg.format or "jpeg").lower()
        fmt = "png" if "png" in fmt_raw else ("webp" if "webp" in fmt_raw else "jpeg")
        with self._lock:
            self._frames[name] = (raw, fmt, int(time.time() * 1000))

    def snapshots(self, selected: str = "") -> dict[str, tuple[bytes, str, int]]:
        """取指定视角的最新帧；selected 为空表示按配置顺序返回全部。

        返回 {视角名: (图像字节, 格式, 时间戳毫秒)}。
        """
        with self._lock:
            names = (
                [name.strip() for name in selected.split(",") if name.strip()]
                if selected else list(self._topics)
            )
            return {name: self._frames[name] for name in names if name in self._frames}

    def topic_names(self) -> dict[str, str]:
        """暴露当前订阅的话题，方便 /health 排查配置。"""
        return dict(self._topics)


CAMERA: CameraNode


def _mime(fmt: str) -> str:
    """把 ROS 里的图像格式转成 MIME 类型。"""
    return "image/jpeg" if fmt.lower() in {"jpeg", "jpg"} else f"image/{fmt}"


class Handler(BaseHTTPRequestHandler):
    """对 Agent 暴露 /health、/frame（JSON）和 /image.jpg（单图）。"""

    def _send(self, status: int, content_type: str, raw: bytes,
              headers: dict[str, str] | None = None) -> None:
        """发一段原始字节，统一 no-store；客户端断开连接时静默忽略。"""
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, status: int, body: dict[str, Any]) -> None:
        """以 JSON 形式应答。"""
        self._send(status, "application/json; charset=utf-8", json.dumps(body, ensure_ascii=False).encode("utf-8"))

    def do_GET(self) -> None:
        """三种读法：健康检查、单图（浏览器预览）、JSON 帧（Agent 用）。"""
        url = urlparse(self.path)
        path = url.path
        selected = parse_qs(url.query).get("camera", [""])[0]
        if path == "/health":
            frames = CAMERA.snapshots()
            self._json(200, {
                "ok": bool(frames),
                "cameras": {
                    name: {"ok": bool(image), "format": fmt, "timestamp_ms": timestamp}
                    for name, (image, fmt, timestamp) in frames.items()
                },
                "topics": CAMERA.topic_names(),
            })
            return
        if path in {"/image.jpg", "/frame"}:
            frames = CAMERA.snapshots(selected)
            if not frames:
                self._json(503, {"ok": False, "error": "frame_not_ready", "camera": selected})
                return
            if path == "/image.jpg":
                image, fmt, timestamp_ms = next(iter(frames.values()))
                self._send(200, _mime(fmt), image, headers={"X-Frame-Timestamp-Ms": str(timestamp_ms)})
                return
            images: dict[str, str] = {}
            timestamps: dict[str, int] = {}
            formats: dict[str, str] = {}
            for name, (image, fmt, timestamp_ms) in frames.items():
                images[name] = f"data:{_mime(fmt)};base64," + base64.b64encode(image).decode("ascii")
                timestamps[name] = timestamp_ms
                formats[name] = fmt
            observation = {
                "images": images,
                "joints": [],
                "eef": {},
                "measurements": {},
                "source": "ros-camera",
                "cameras": list(images),
                # 多视角时以主视角 head 时间戳为准，避免辅视角持续推高时间戳掩盖 head 冻结。
                "timestamp_ms": timestamps["head"] if "head" in timestamps else max(timestamps.values()),
            }
            self._json(200, {
                "ok": True,
                "observation": observation,
                "meta": {"timestamps_ms": timestamps, "formats": formats},
            })
            return
        if path in {"/", "/index.html"}:
            cameras = CAMERA.topic_names()
            cards = "".join(
                f"<section><h2>{html_lib.escape(name)}</h2><img data-camera='{html_lib.escape(name, quote=True)}'></section>"
                for name in cameras
            )
            html = f"""<!doctype html><meta charset='utf-8'>
<title>Starbucks camera bridge</title>
<style>body{{font-family:system-ui;margin:24px;background:#222;color:#eee}}main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:16px}}img{{max-width:100%;height:auto;background:#111}}section{{border:1px solid #555;padding:12px}}</style>
<h1>ROS cameras</h1><main>{cards}</main><script>
async function preview(img) {{
  const url = '/image.jpg?camera=' + encodeURIComponent(img.dataset.camera);
  const periodMs = 1000 / 30;
  while (true) {{
    if (document.hidden) {{
      await new Promise(resolve => document.addEventListener('visibilitychange', resolve, {{once: true}}));
      continue;
    }}
    const start = performance.now();
    const loaded = await new Promise(resolve => {{
      let done = false;
      const finish = ok => {{ if (done) return; done = true; clearTimeout(timer); resolve(ok); }};
      const timer = setTimeout(() => finish(false), 5000);
      img.onload = () => finish(true);
      img.onerror = () => finish(false);
      img.src = url + '&t=' + Date.now();
    }});
    const delay = loaded ? Math.max(0, periodMs - (performance.now() - start)) : 1000;
    await new Promise(resolve => setTimeout(resolve, delay));
  }}
}}
document.querySelectorAll('img[data-camera]').forEach(preview);
</script>""".encode("utf-8")
            self._send(200, "text/html; charset=utf-8", html)
            return
        self._json(404, {"ok": False, "error": "not_found"})

    def log_request(self, code="-", size="-") -> None:
        """正常预览约 30 帧/秒，只在出异常时才写日志。"""
        if code != 200:
            super().log_request(code, size)


def _parse_topics(values: list[str] | None) -> dict[str, str]:
    """解析 --topic 参数，支持「名字=话题」；只给话题时名字默认 front。"""
    if not values:
        return dict(DEFAULT_TOPICS)
    topics: dict[str, str] = {}
    for value in values:
        if "=" in value:
            name, topic = value.split("=", 1)
        else:
            name, topic = "front", value
        name, topic = name.strip(), topic.strip()
        if name and topic:
            topics[name] = topic
    return topics or dict(DEFAULT_TOPICS)


def main() -> None:
    """启动相机桥接：ROS 订阅跑在后台线程，HTTP 服务跑在主线程。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", action="append", help="相机名=ROS CompressedImage topic，可重复")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8003)
    args = parser.parse_args()

    global CAMERA
    rclpy.init()
    CAMERA = CameraNode(_parse_topics(args.topic))
    spin_thread = threading.Thread(target=rclpy.spin, args=(CAMERA,), daemon=True)
    spin_thread.start()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(0)))
    print(f"Camera bridge listening on http://{args.host}:{args.port} cameras={CAMERA.topic_names()}", flush=True)
    try:
        server.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        server.server_close()
        if rclpy.ok():
            rclpy.shutdown()
        spin_thread.join(timeout=1.0)
        try:
            CAMERA.destroy_node()
        except Exception:
            pass


if __name__ == "__main__":
    main()
