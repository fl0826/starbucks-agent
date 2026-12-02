#!/usr/bin/env python3
"""CLI/HTTP command interface for Astribot S1 chassis navigation.

Examples (dry-run by default):
  python tools/astribot_navigation.py goto --x 1 --y 0 --yaw-deg 0
  python tools/astribot_navigation.py relative --forward-m 1 --turn-deg 20
  python tools/astribot_navigation.py server --port 8877

Real motion requires --enable-motion --confirm-motion MOVE. The ros2-ssh backend runs the ROS 2 bridge on the Orin.
The SDK world frame is local robot world coordinates, not GPS/geodetic Earth.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decision.navigation.controller import (  # noqa: E402
    AstribotSdkBackend,
    DryRunBackend,
    Navigator,
    Pose2D,
)
from decision.navigation.exploration import ExplorationController  # noqa: E402
from decision.navigation.http_api import NavigationApi  # noqa: E402
from decision.navigation.mapping import (  # noqa: E402
    MapBuilder,
    MappingSession,
    NullScanProvider,
    Ros2ScanProvider,
    RosLaserScanProvider,
)
from decision.navigation.places import WaypointStore  # noqa: E402
from decision.navigation.ros2_backend import Ros2SshBackend  # noqa: E402
from decision.navigation.visual_localization import VisualRelocalizer, decode_base64_image  # noqa: E402
from tools.navigation_ui import INDEX_HTML  # noqa: E402


def _backend(args):
    if args.backend == "dry-run":
        return DryRunBackend()
    if not (args.enable_motion and args.confirm_motion == "MOVE"):
        raise SystemExit(
            f"{args.backend} motion is locked. Use --enable-motion --confirm-motion MOVE "
            "only after the robot area is clear and an operator is ready."
        )
    if args.backend == "ros2-ssh":
        return Ros2SshBackend(ssh_host=args.orin_host)
    return AstribotSdkBackend(freq_hz=args.rate_hz)


def _navigator(args):
    return Navigator(
        _backend(args),
        max_linear_speed_mps=args.max_linear_speed,
        max_angular_speed_rps=args.max_angular_speed,
        rate_hz=args.rate_hz,
        hold_timeout_s=args.hold_timeout,
    )


def _mapping(args, navigator):
    if args.backend == "sdk":
        provider = RosLaserScanProvider(args.lidar_topic)
    elif args.backend == "ros2-ssh":
        provider = Ros2ScanProvider(navigator.backend)
    else:
        provider = NullScanProvider()
    builder = MapBuilder(
        resolution_m=args.map_resolution,
        max_range_m=args.map_max_range,
        max_points_per_scan=args.map_max_points,
        local_radius_m=args.map_local_radius,
        near_field_radius_m=args.near_field_radius,
    )
    return MappingSession(
        navigator.backend,
        provider,
        output_dir=args.map_dir,
        sample_period_s=args.map_sample_period,
        builder=builder,
        near_field_radius_m=args.near_field_radius,
    )


def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


MAX_JSON_BODY_BYTES = 10 * 1024 * 1024


class NavigationHttpHandler(BaseHTTPRequestHandler):
    navigator: Navigator
    mapping: MappingSession
    places: WaypointStore
    exploration: ExplorationController
    localization: VisualRelocalizer
    navigation_api: NavigationApi

    def _send_bytes(self, code: int, content_type: str, data: bytes) -> None:
        try:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _reply(self, code: int, payload: Any) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(code, "application/json; charset=utf-8", data)

    def _read_json(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid Content-Length") from exc
        if length < 0 or length > MAX_JSON_BODY_BYTES:
            raise ValueError("invalid Content-Length")
        payload = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(payload, dict):
            raise TypeError("JSON body must be an object")
        return payload

    def _drain_body(self) -> None:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except (TypeError, ValueError):
            return
        if 0 < length <= MAX_JSON_BODY_BYTES:
            try:
                self.rfile.read(length)
            except OSError:
                pass

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            self._send_bytes(200, "text/html; charset=utf-8", INDEX_HTML.encode("utf-8"))
            return
        if path == "/mapping/status":
            self._reply(200, self.mapping.status())
            return
        if path == "/mapping/visual":
            self._reply(200, self.mapping.visual())
            return
        if path == "/places":
            self._reply(200, self.places.list())
            return
        if path == "/routes":
            self._reply(200, self.navigation_api.routes.list())
            return
        if path == "/zones":
            self._reply(200, self.navigation_api.zones.list())
            return
        if path == "/scene":
            self._reply(200, self.navigation_api.scene_snapshot())
            return
        if path == "/exploration/status":
            self._reply(200, self.exploration.status())
            return
        if path == "/localization/status":
            self._reply(200, self.localization.status())
            return
        if path == "/mapping/preview.svg":
            output = self.mapping.status().get("output") or {}
            svg_path = output.get("svg")
            if not svg_path or not Path(svg_path).is_file():
                self._reply(404, {"error": "map preview unavailable"})
                return
            self._send_bytes(200, "image/svg+xml", Path(svg_path).read_bytes())
            return
        if path == "/location":
            try:
                self._reply(200, self.navigation_api.location())
            except Exception as exc:
                self._reply(503, {"ok": False, "station": "", "pose": [], "error": str(exc)})
            return
        if path != "/status":
            self._reply(404, {"error": "not found"})
            return
        self._reply(200, self.navigation_api.status())

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path in ("/go_to", "/move_relative", "/cancel"):
            req_id = ""
            try:
                payload = self._read_json()
                req_id = str(payload.get("request_id") or "").strip()
                if path == "/go_to":
                    result = self.navigation_api.go_to(payload)
                    code = 409 if result.get("error") == "navigation_busy" else 200
                    self._reply(code, result)
                elif path == "/move_relative":
                    result = self.navigation_api.move_relative(payload)
                    code = 409 if result.get("error") == "navigation_busy" else 200
                    self._reply(code, result)
                else:
                    result = self.navigation_api.cancel(payload)
                    self._reply(200, result)
            except (TypeError, ValueError, KeyError) as exc:
                self._reply(400, {"ok": False, "request_id": req_id, "error": str(exc)})
            except Exception as exc:
                self._reply(500, {"ok": False, "request_id": req_id, "error": str(exc)})
            return
        if path in ("/origin/set", "/origin/reset"):
            self._drain_body()
            try:
                res = (
                    self.navigation_api.set_origin()
                    if path == "/origin/set"
                    else self.navigation_api.reset_origin()
                )
                self._reply(200, res)
            except RuntimeError as exc:
                code = 409 if "while navigation is active" in str(exc) else 503
                self._reply(code, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._reply(500, {"ok": False, "error": str(exc)})
            return
        if path == "/speed":
            try:
                self._reply(200, self.navigation_api.set_speed(self._read_json()))
            except RuntimeError as exc:
                self._reply(409, {"ok": False, "error": str(exc)})
            except (KeyError, TypeError, ValueError) as exc:
                self._reply(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._reply(500, {"ok": False, "error": str(exc)})
            return
        if path == "/places/save":
            try:
                payload = self._read_json()
                self._reply(200, self.navigation_api.save_current_place(payload["name"]))
            except (KeyError, TypeError, ValueError) as exc:
                self._reply(400, {"error": str(exc)})
            except (RuntimeError, OSError) as exc:
                self._reply(503, {"error": str(exc)})
            return
        if path == "/places/save-at":
            try:
                payload = self._read_json()
                self._reply(200, self.navigation_api.save_place_at(
                    payload["name"],
                    payload["x"],
                    payload["y"],
                    payload.get("yaw_rad", 0.0),
                ))
            except (KeyError, TypeError, ValueError) as exc:
                self._reply(400, {"error": str(exc)})
            except OSError as exc:
                self._reply(500, {"error": str(exc)})
            return
        if path == "/places/rename":
            try:
                payload = self._read_json()
                self._reply(200, self.navigation_api.rename_place(payload["old_name"], payload["new_name"]))
            except (KeyError, TypeError, ValueError) as exc:
                self._reply(400, {"error": str(exc)})
            except OSError as exc:
                self._reply(500, {"error": str(exc)})
            return
        if path == "/places/delete":
            try:
                payload = self._read_json()
                res = self.navigation_api.delete_place(payload["name"])
                self._reply(200, res["places"])
            except (KeyError, TypeError, ValueError) as exc:
                self._reply(400, {"error": str(exc)})
            except OSError as exc:
                self._reply(500, {"error": str(exc)})
            return
        if path == "/routes/save":
            try:
                payload = self._read_json()
                raw_bi = payload.get("bidirectional", True)
                if not isinstance(raw_bi, bool):
                    raise ValueError("bidirectional must be a boolean")
                waypoints = payload["waypoints"]
                if not isinstance(waypoints, list):
                    raise ValueError("waypoints must be a list")
                for wp in waypoints:
                    self.places.get(wp)
                saved = self.navigation_api.routes.save(
                    waypoints,
                    name=str(payload.get("name") or ""),
                    bidirectional=raw_bi,
                    route_id=payload.get("id"),
                )
                self._reply(200, saved)
            except (KeyError, TypeError, ValueError) as exc:
                self._reply(400, {"error": str(exc)})
            except OSError as exc:
                self._reply(500, {"error": str(exc)})
            return
        if path == "/routes/delete":
            try:
                payload = self._read_json()
                self._reply(200, self.navigation_api.routes.delete(payload["id"]))
            except (KeyError, TypeError, ValueError) as exc:
                self._reply(400, {"error": str(exc)})
            except OSError as exc:
                self._reply(500, {"error": str(exc)})
            return
        if path == "/zones/save":
            try:
                payload = self._read_json()
                saved = self.navigation_api.zones.save(
                    str(payload.get("name") or "障碍区域"),
                    payload["x1"],
                    payload["y1"],
                    payload["x2"],
                    payload["y2"],
                    zone_id=payload.get("id"),
                )
                self._reply(200, saved)
            except (KeyError, TypeError, ValueError) as exc:
                self._reply(400, {"error": str(exc)})
            except OSError as exc:
                self._reply(500, {"error": str(exc)})
            return
        if path == "/zones/delete":
            try:
                payload = self._read_json()
                self._reply(200, self.navigation_api.zones.delete(payload["id"]))
            except (KeyError, TypeError, ValueError) as exc:
                self._reply(400, {"error": str(exc)})
            except OSError as exc:
                self._reply(500, {"error": str(exc)})
            return
        if path == "/mapping/start":
            try:
                self._reply(200, self.mapping.start())
            except Exception as exc:
                self._reply(400, {"error": str(exc)})
            return
        if path == "/mapping/quick-scan":
            try:
                payload = self._read_json()
                duration = float(payload.get("duration_s", 8.0))
                self._reply(200, self.mapping.quick_scan(duration))
            except Exception as exc:
                self._reply(400, {"error": str(exc)})
            return
        if path == "/mapping/stop":
            try:
                self._reply(200, self.mapping.stop(save=True))
            except Exception as exc:
                self._reply(400, {"error": str(exc)})
            return
        if path == "/mapping/save":
            try:
                self._reply(200, self.mapping.save())
            except Exception as exc:
                self._reply(400, {"error": str(exc)})
            return
        if path == "/mapping/edit":
            try:
                payload = self._read_json()
                result = self.mapping.edit(
                    float(payload["x"]),
                    float(payload["y"]),
                    bool(payload.get("occupied", True)),
                )
                self._reply(200, result)
            except (KeyError, TypeError, ValueError) as exc:
                self._reply(400, {"error": str(exc)})
            return
        if path == "/exploration/preview":
            try:
                self._reply(200, self.exploration.preview())
            except Exception as exc:
                self._reply(400, {"error": str(exc)})
            return
        if path == "/exploration/start":
            try:
                payload = self._read_json()
                self._reply(409, self.exploration.start(str(payload.get("confirmation", ""))))
            except Exception as exc:
                self._reply(400, {"error": str(exc)})
            return
        if path == "/exploration/stop":
            self._reply(200, self.exploration.stop())
            return
        if path == "/localization/reference":
            try:
                payload = self._read_json()
                pose = Pose2D(float(payload["x"]), float(payload["y"]), float(payload.get("yaw_rad", 0.0)))
                result = self.localization.add_reference(
                    str(payload["name"]), pose, decode_base64_image(payload["image_base64"])
                )
                self._reply(200, result)
            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                self._reply(400, {"error": str(exc)})
            return
        if path == "/localization/current-reference":
            try:
                payload = self._read_json()
                name = str(payload.get("name", "")).strip()
                get_image = getattr(self.navigator.backend, "get_image", None)
                image = get_image() if callable(get_image) else None
                if not image or not image.get("data"):
                    raise RuntimeError("当前桥接没有收到相机图像")
                pose = self.navigator.backend.get_pose()
                result = self.localization.add_reference(
                    name, pose, decode_base64_image(image["data"])
                )
                self._reply(200, result)
            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                self._reply(400, {"error": str(exc)})
            return
        if path == "/localization/match":
            try:
                payload = self._read_json()
                radar = payload.get("radar_pose")
                radar_pose = (
                    Pose2D(float(radar["x"]), float(radar["y"]), float(radar.get("yaw_rad", 0.0)))
                    if isinstance(radar, dict) else self.navigator.backend.get_pose()
                )
                result = self.localization.match(decode_base64_image(payload["image_base64"]), radar_pose)
                self._reply(200, result)
            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                self._reply(400, {"error": str(exc)})
            return
        if path == "/localization/current-match":
            try:
                get_image = getattr(self.navigator.backend, "get_image", None)
                image = get_image() if callable(get_image) else None
                if not image or not image.get("data"):
                    raise RuntimeError("当前桥接没有收到相机图像")
                result = self.localization.match(
                    decode_base64_image(image["data"]),
                    self.navigator.backend.get_pose(),
                )
                self._reply(200, result)
            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                self._reply(400, {"error": str(exc)})
            return
        if path != "/command":
            self._reply(404, {"error": "not found"})
            return
        try:
            payload = self._read_json()
            result = self.navigation_api.run_legacy_command(payload)
            self._reply(200, result)
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            self._reply(400, {"error": str(exc)})
        except Exception as exc:
            self._reply(500, {"error": str(exc)})

    def log_message(self, fmt: str, *args: Any) -> None:
        return None


def make_http_handler(
    navigator: Navigator,
    mapping: MappingSession,
    places: WaypointStore,
    exploration: ExplorationController,
    localization: VisualRelocalizer,
    navigation_api: NavigationApi,
) -> type[NavigationHttpHandler]:
    return type(
        "BoundNavigationHttpHandler",
        (NavigationHttpHandler,),
        {
            "navigator": navigator,
            "mapping": mapping,
            "places": places,
            "exploration": exploration,
            "localization": localization,
            "navigation_api": navigation_api,
        },
    )


def run_server(args) -> int:
    navigator = _navigator(args)
    mapping = None
    navigation_api = None
    server = None
    prev_term = None
    try:
        mapping = _mapping(args, navigator)
        places = WaypointStore(args.place_file)
        navigation_api = NavigationApi(navigator, places)
        exploration = ExplorationController(navigator, mapping)
        localization = VisualRelocalizer(args.visual_reference_dir)
        handler_cls = make_http_handler(
            navigator, mapping, places, exploration, localization, navigation_api
        )
        server = ThreadingHTTPServer((args.host, args.port), handler_cls)
        server.daemon_threads = True
        if hasattr(signal, "SIGTERM"):
            def _on_term(_signum, _frame):
                raise SystemExit(0)
            prev_term = signal.signal(signal.SIGTERM, _on_term)
        print(f"navigation server listening on http://{args.host}:{args.port}", flush=True)
        server.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        return 0
    finally:
        if prev_term is not None:
            signal.signal(signal.SIGTERM, prev_term)
        cleanups = []
        if server is not None:
            cleanups.append(server.server_close)
        if navigation_api is not None:
            cleanups.append(navigation_api.shutdown_cancel)
        cleanups.append(lambda: navigator.cancel_if_active(closing=True))
        if mapping is not None:
            cleanups.append(mapping.close)
        cleanups.append(navigator.close)
        for cleanup in cleanups:
            try:
                cleanup()
            except Exception:
                pass
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("dry-run", "ros2-ssh", "sdk"), default="dry-run")
    parser.add_argument("--orin-host", default="192.168.0.11",
                        help="Orin control host IP/hostname for the ros2-ssh backend")
    parser.add_argument("--enable-motion", action="store_true")
    parser.add_argument("--confirm-motion", default="")
    parser.add_argument("--rate-hz", type=float, default=30.0)
    parser.add_argument("--hold-timeout", type=float, default=2.5,
                        help="Feedback settle hold timeout in seconds")
    parser.add_argument("--max-linear-speed", type=float, default=0.15)
    parser.add_argument("--max-angular-speed", type=float, default=0.2617993878)
    parser.add_argument("--lidar-topic", default="/astribot_lidar/left_scan")
    parser.add_argument("--map-dir", default="data/quick_maps")
    parser.add_argument("--map-resolution", type=float, default=0.05)
    parser.add_argument("--map-max-range", type=float, default=12.0)
    parser.add_argument("--map-max-points", type=int, default=720,
                        help="每帧最多保留的局部点，降低重复雷达回波")
    parser.add_argument("--map-local-radius", type=float, default=4.0,
                        help="以首次扫描位置为中心的局部地图半径，单位米")
    parser.add_argument("--map-sample-period", type=float, default=0.10)
    parser.add_argument("--near-field-radius", type=float, default=0.35,
                        help="仅从可视化雷达中滤除机器人近身自反射，单位米")
    parser.add_argument("--place-file", default="data/quick_maps/waypoints.json")
    parser.add_argument("--visual-reference-dir", default="data/quick_maps/visual_refs")
    sub = parser.add_subparsers(dest="command", required=True)

    goto = sub.add_parser("goto")
    goto.add_argument("--x", type=float, required=True)
    goto.add_argument("--y", type=float, required=True)
    goto.add_argument("--yaw-deg", type=float, default=0.0)

    relative = sub.add_parser("relative")
    relative.add_argument("--forward-m", type=float, default=0.0)
    relative.add_argument("--left-m", type=float, default=0.0)
    relative.add_argument("--turn-deg", type=float, default=0.0)

    sub.add_parser("status")
    sub.add_parser("stop")

    save_place = sub.add_parser("save-place")
    save_place.add_argument("name")
    goto_place = sub.add_parser("goto-place")
    goto_place.add_argument("name")
    sub.add_parser("places")

    server = sub.add_parser("server")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8877)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "server":
        return run_server(args)
    if args.command == "places":
        _print_json(WaypointStore(args.place_file).list())
        return 0
    navigator = _navigator(args)
    try:
        if args.command == "status":
            _print_json(navigator.status())
        elif args.command == "stop":
            navigator.cancel()
            _print_json(navigator.status())
        elif args.command == "goto":
            _print_json(navigator.goto(Pose2D(args.x, args.y, math.radians(args.yaw_deg))))
        elif args.command == "relative":
            _print_json(navigator.relative(args.forward_m, args.left_m, args.turn_deg))
        elif args.command in ("save-place", "goto-place"):
            places = WaypointStore(args.place_file)
            if args.command == "save-place":
                _print_json({"name": args.name, "pose": places.save(args.name, navigator.backend.get_pose())})
            else:
                place = places.get(args.name)
                _print_json(navigator.goto(Pose2D(place["x"], place["y"], place["yaw_rad"])))
    except KeyboardInterrupt:
        try:
            navigator.cancel_if_active(closing=True)
        except Exception:
            pass
        return 130
    finally:
        navigator.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
