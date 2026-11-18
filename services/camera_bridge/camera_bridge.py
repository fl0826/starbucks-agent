"""在 Orin 上订阅 ROS 2 压缩图像，通过 HTTP 提供最新相机帧。"""

from __future__ import annotations

import argparse
import base64
import json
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
    def __init__(self, topics: dict[str, str]) -> None:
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
        with self._lock:
            self._frames[name] = (
                bytes(msg.data),
                str(msg.format or "jpeg").split(";", 1)[0],
                int(time.time() * 1000),
            )

    def snapshots(self, selected: str = "") -> dict[str, tuple[bytes, str, int]]:
        with self._lock:
            if selected:
                names = [name.strip() for name in selected.split(",") if name.strip()]
                return {
                    name: self._frames[name]
                    for name in names
                    if name in self._frames
                }
            return dict(self._frames)

    def topic_names(self) -> dict[str, str]:
        return dict(self._topics)


CAMERA: CameraNode


def _mime(fmt: str) -> str:
    return "image/jpeg" if fmt.lower() in {"jpeg", "jpg"} else f"image/{fmt}"


class Handler(BaseHTTPRequestHandler):
    def _json(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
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
        if path == "/image.jpg":
            frames = CAMERA.snapshots(selected)
            if not frames:
                self._json(503, {"ok": False, "error": "frame_not_ready", "camera": selected})
                return
            image, _, _ = next(iter(frames.values()))
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(image)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(image)
            return
        if path == "/frame":
            frames = CAMERA.snapshots(selected)
            if not frames:
                self._json(503, {"ok": False, "error": "frame_not_ready", "camera": selected})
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
                "timestamp_ms": max(timestamps.values()),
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
                f"<section><h2>{name}</h2><img data-camera='{name}'></section>"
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
      img.onload = () => resolve(true);
      img.onerror = () => resolve(false);
      img.src = url + '&t=' + Date.now();
    }});
    const delay = loaded ? Math.max(0, periodMs - (performance.now() - start)) : 1000;
    await new Promise(resolve => setTimeout(resolve, delay));
  }}
}}
document.querySelectorAll('img[data-camera]').forEach(preview);
</script>""".encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        self._json(404, {"ok": False, "error": "not_found"})

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[camera-bridge] {self.address_string()} - {fmt % args}")


def _parse_topics(values: list[str] | None) -> dict[str, str]:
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
    print(f"Camera bridge listening on http://{args.host}:{args.port} cameras={CAMERA.topic_names()}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        CAMERA.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
