"""Read-only visual relocalization support for the local navigation map.

The chassis pose remains the primary estimate.  A camera frame is matched to
operator-recorded reference frames and produces a candidate pose only when the
image score and the distance from the current pose are both plausible.  This
module never publishes a chassis command; a caller must decide whether and
when to apply an accepted correction.
"""

from __future__ import annotations

import base64
import io
import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .controller import Pose2D, normalize_angle


@dataclass(frozen=True)
class VisualReference:
    name: str
    pose: Pose2D
    descriptor: tuple[float, ...]
    image_path: str


def _decode_image(data: bytes):
    if not data or len(data) > 12 * 1024 * 1024:
        raise ValueError("image is empty or larger than 12 MiB")
    try:
        from PIL import Image
    except Exception as exc:  # pragma: no cover - optional runtime dependency
        raise RuntimeError("Pillow is required for visual localization") from exc
    try:
        image = Image.open(io.BytesIO(data)).convert("L")
        image.load()
    except Exception as exc:
        raise ValueError("image bytes are not a readable PNG/JPEG frame") from exc
    # Normalized intensity + coarse gradients are simple, deterministic, and
    # tolerate small exposure changes without requiring an OpenCV deployment.
    image = image.resize((32, 24))
    pixel_iter = getattr(image, "get_flattened_data", image.getdata)()
    raw = [float(value) / 255.0 for value in pixel_iter]
    mean = sum(raw) / max(1, len(raw))
    variance = sum((value - mean) ** 2 for value in raw) / max(1, len(raw))
    scale = max(math.sqrt(variance), 1e-4)
    pixels = [(value - mean) / scale for value in raw]
    width, height = 32, 24
    gradient = []
    for row in range(height):
        for col in range(width):
            index = row * width + col
            gx = pixels[index + 1] - pixels[index] if col + 1 < width else 0.0
            gy = pixels[index + width] - pixels[index] if row + 1 < height else 0.0
            gradient.append(math.sqrt(gx * gx + gy * gy))
    vector = pixels + gradient
    norm = math.sqrt(sum(value * value for value in vector))
    if not math.isfinite(norm) or norm <= 1e-6:
        raise ValueError("image contains no usable visual signal")
    return tuple(float(value / norm) for value in vector)


def _similarity(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    score = sum(a * b for a, b in zip(left, right))
    # Cosine similarity is [-1, 1]; map it to a confidence-like [0, 1].
    return max(0.0, min(1.0, (score + 1.0) * 0.5))


class VisualRelocalizer:
    """Reference-frame matcher and guarded radar/vision pose fusion."""

    def __init__(
        self,
        reference_dir: str | Path = "data/quick_maps/visual_refs",
        *,
        min_score: float = 0.82,
        max_correction_m: float = 2.0,
        max_correction_yaw_rad: float = math.radians(60.0),
    ) -> None:
        if not 0.0 < min_score <= 1.0:
            raise ValueError("min_score must be in (0, 1]")
        if max_correction_m <= 0 or max_correction_yaw_rad <= 0:
            raise ValueError("visual correction limits must be positive")
        self.reference_dir = Path(reference_dir)
        self.reference_dir.mkdir(parents=True, exist_ok=True)
        self.min_score = float(min_score)
        self.max_correction_m = float(max_correction_m)
        self.max_correction_yaw_rad = float(max_correction_yaw_rad)
        self._lock = threading.RLock()
        self._references: dict[str, VisualReference] = {}
        self._last: dict[str, Any] | None = None
        self._load_index()

    @staticmethod
    def _safe_name(name: str) -> str:
        value = str(name).strip()
        if not value or len(value) > 80 or any(ch not in "-_ .0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" for ch in value):
            raise ValueError("reference name contains unsupported characters")
        return value.replace(" ", "_")

    def _load_index(self) -> None:
        path = self.reference_dir / "index.json"
        if not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            for item in data.get("references", []):
                image_path = self.reference_dir / str(item["image"])
                if not image_path.is_file():
                    continue
                image_bytes = image_path.read_bytes()
                descriptor = _decode_image(image_bytes)
                pose = Pose2D(float(item["x"]), float(item["y"]), float(item["yaw_rad"]))
                name = self._safe_name(item["name"])
                self._references[name] = VisualReference(name, pose, descriptor, str(image_path))
        except Exception:
            # A corrupt optional index must not prevent normal navigation.
            self._references = {}

    def _save_index(self) -> None:
        items = []
        for ref in sorted(self._references.values(), key=lambda item: item.name):
            items.append({"name": ref.name, "x": ref.pose.x, "y": ref.pose.y,
                          "yaw_rad": ref.pose.yaw, "image": Path(ref.image_path).name})
        (self.reference_dir / "index.json").write_text(
            json.dumps({"format": "visual_references", "references": items}, indent=2),
            encoding="utf-8",
        )

    def add_reference(self, name: str, pose: Pose2D, image_bytes: bytes) -> dict[str, Any]:
        safe_name = self._safe_name(name)
        descriptor = _decode_image(image_bytes)
        image_path = self.reference_dir / f"{safe_name}.png"
        try:
            from PIL import Image
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            image.save(image_path, format="PNG")
        except Exception as exc:
            raise ValueError("could not store visual reference image") from exc
        with self._lock:
            self._references[safe_name] = VisualReference(
                safe_name, pose.normalized(), descriptor, str(image_path)
            )
            self._save_index()
        return self.status()

    def match(self, image_bytes: bytes, radar_pose: Optional[Pose2D] = None) -> dict[str, Any]:
        descriptor = _decode_image(image_bytes)
        with self._lock:
            references = list(self._references.values())
        if not references:
            result = {"accepted": False, "reason": "no visual reference frames", "score": 0.0}
            self._last = result
            return result
        ranked = sorted(((float(_similarity(descriptor, ref.descriptor)), ref) for ref in references),
                        key=lambda item: item[0], reverse=True)
        score, reference = ranked[0]
        visual_pose = reference.pose
        consistency = 1.0
        distance = None
        yaw_delta = None
        accepted = score >= self.min_score
        fused = visual_pose
        if radar_pose is not None:
            distance = math.hypot(visual_pose.x - radar_pose.x, visual_pose.y - radar_pose.y)
            yaw_delta = abs(normalize_angle(visual_pose.yaw - radar_pose.yaw))
            consistency = max(0.0, 1.0 - 0.5 * distance / self.max_correction_m
                              - 0.5 * yaw_delta / self.max_correction_yaw_rad)
            accepted = accepted and distance <= self.max_correction_m and yaw_delta <= self.max_correction_yaw_rad
            # Vision only makes a bounded correction.  It never snaps the
            # robot to a far-away visual reference on image similarity alone.
            alpha = min(0.5, max(0.15, (score - self.min_score) / max(1e-6, 1.0 - self.min_score) * 0.5))
            fused = Pose2D(
                radar_pose.x + alpha * (visual_pose.x - radar_pose.x),
                radar_pose.y + alpha * (visual_pose.y - radar_pose.y),
                normalize_angle(radar_pose.yaw + alpha * normalize_angle(visual_pose.yaw - radar_pose.yaw)),
            )
        confidence = max(0.0, min(1.0, 0.75 * score + 0.25 * consistency))
        result = {
            "accepted": bool(accepted),
            "reason": "accepted" if accepted else "score or pose consistency below threshold",
            "reference": reference.name,
            "score": score,
            "confidence": confidence,
            "visual_pose": {"x": visual_pose.x, "y": visual_pose.y, "yaw_rad": visual_pose.yaw},
            "fused_pose": {"x": fused.x, "y": fused.y, "yaw_rad": fused.yaw},
            "distance_m": distance,
            "yaw_delta_rad": yaw_delta,
            "reference_count": len(references),
        }
        with self._lock:
            self._last = result
        return result

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "reference_count": len(self._references),
                "references": [name for name in sorted(self._references)],
                "last_match": self._last,
                "min_score": self.min_score,
                "max_correction_m": self.max_correction_m,
            }


def decode_base64_image(value: str) -> bytes:
    """Decode a plain or data-URL base64 image for the HTTP API."""
    text = str(value or "")
    if "," in text and text.startswith("data:"):
        text = text.split(",", 1)[1]
    try:
        return base64.b64decode(text, validate=True)
    except Exception as exc:
        raise ValueError("image_base64 is not valid base64") from exc
