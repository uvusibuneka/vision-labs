"""Трекинг плоского объекта по ключевым точкам (ЛР2).

Первый кадр видео служит шаблоном объекта. Дескрипторы шаблона (SIFT или
ORB) сопоставляются с каждым следующим кадром (BFMatcher + тест Лоу),
гомография «шаблон → кадр» оценивается робастным MAGSAC. Углы шаблона
проектируются этой гомографией — получается ориентированный
четырёхугольник вокруг объекта.

Чтобы объект оставался наблюдаемым, когда камера отъезжает и он
уменьшается, шаблон описывается на нескольких масштабах (пирамида
масштабов): точки каждого уровня переводятся обратно в координаты
исходного шаблона, поэтому весь диапазон масштабов покрывается одним
проходом сопоставления.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

DetectorName = Literal["sift", "orb"]


@dataclass(frozen=True)
class TrackerConfig:
    """Параметры трекера."""

    detector: DetectorName = "sift"
    max_features: int = 1200
    scale_pyramid: tuple[float, ...] = (1.0, 0.7, 0.5, 0.35, 0.25, 0.18)
    ratio: float = 0.75
    ransac_threshold: float = 3.0
    min_inliers: int = 10
    # keyframes: база дескрипторов для масштабов меньше шаблонных
    strong_inliers: int = 30
    max_keyframes: int = 10
    keyframe_descriptors: int = 400
    keyframe_area_ratio: float = 0.40
    keyframe_scale_step: float = 0.75
    keyframe_interval: int = 60


@dataclass
class TrackResult:
    """Результат обработки одного кадра."""

    found: bool = False
    quad: np.ndarray | None = None
    inliers: int = 0
    matches: int = 0
    area: float = 0.0
    inlier_points: np.ndarray = field(default_factory=lambda: np.empty((0, 2), np.float32))
    keyframe_added: bool = False


@dataclass
class _Keyframe:
    """Часть надёжных совпадений кадра в координатах шаблона."""

    descriptors: np.ndarray
    points: np.ndarray
    area: float
    frame_index: int


class KeypointTracker:
    """Отслеживает плоский текстурированный объект, заданный первым кадром."""

    def __init__(self, template_bgr: np.ndarray, config: TrackerConfig | None = None) -> None:
        if template_bgr is None or template_bgr.size == 0:
            raise ValueError("пустой шаблон")
        self.config = config or TrackerConfig()
        self.template = template_bgr
        self.height, self.width = template_bgr.shape[:2]

        self.detector, self.norm = _make_detector(self.config.detector, self.config.max_features)
        self.matcher = cv2.BFMatcher(self.norm)

        gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
        self._base_des, self._base_pts = self._describe_pyramid(gray)
        if len(self._base_pts) == 0:
            raise ValueError("в первом кадре не найдено ключевых точек")

        self._keyframes: list[_Keyframe] = []
        self._db_des = self._base_des
        self._db_pts = self._base_pts
        self._frame_index = 0

        corners = np.float32([[0, 0], [self.width, 0], [self.width, self.height], [0, self.height]])
        self._corners = corners.reshape(-1, 1, 2)

    # ------------------------------------------------------------------ public
    def process(self, frame_bgr: np.ndarray) -> TrackResult:
        """Обрабатывает один кадр видео."""
        frame_index = self._frame_index
        self._frame_index += 1
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        result = TrackResult()
        if descriptors is None or len(keypoints) < 4:
            return result

        knn = self.matcher.knnMatch(self._db_des, descriptors, k=2)
        good = [
            m
            for m, n in (pair for pair in knn if len(pair) == 2)
            if m.distance < self.config.ratio * n.distance
        ]
        result.matches = len(good)
        if len(good) < 8:
            return result

        src = np.float32([self._db_pts[m.queryIdx] for m in good])
        dst = np.float32([keypoints[m.trainIdx].pt for m in good])
        homography, mask = cv2.findHomography(
            src, dst, cv2.USAC_MAGSAC, self.config.ransac_threshold, maxIters=5000, confidence=0.999
        )
        if homography is None or mask is None:
            return result

        mask = mask.ravel().astype(bool)
        inliers = int(mask.sum())
        result.inliers = inliers
        if inliers < self.config.min_inliers:
            return result

        quad = cv2.perspectiveTransform(self._corners, homography).reshape(-1, 2)
        area = abs(float(cv2.contourArea(quad.astype(np.float32))))
        if not self._valid_geometry(quad, area):
            return result

        result.found = True
        result.quad = quad
        result.area = area
        result.inlier_points = dst[mask]

        result.keyframe_added = self._maybe_add_keyframe(
            frame_index, area, inliers, descriptors, good, mask, src
        )
        return result

    @property
    def keyframe_count(self) -> int:
        return len(self._keyframes)

    # ----------------------------------------------------------------- private
    def _describe_pyramid(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Дескрипторы шаблона на нескольких масштабах, координаты — в шаблонных."""
        descriptors: list[np.ndarray] = []
        points: list[np.ndarray] = []
        for scale in self.config.scale_pyramid:
            image = (
                gray
                if scale == 1.0
                else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            )
            keypoints, des = self.detector.detectAndCompute(image, None)
            if des is None or len(keypoints) < 4:
                continue
            descriptors.append(des)
            points.append(np.float32([kp.pt for kp in keypoints]) / scale)
        if not descriptors:
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        return np.vstack(descriptors), np.vstack(points)

    def _valid_geometry(self, quad: np.ndarray, area: float) -> bool:
        """Отбраковывает вырожденные и неправдоподобные гомографии."""
        if not np.isfinite(quad).all():
            return False
        if area < self.config.min_inliers * 15.0:
            return False
        if not cv2.isContourConvex(quad.astype(np.float32)):
            return False
        # «иголка» не может быть проекцией плоского объекта: у любой
        # проекции прямоугольника компактность 4πA/P² ≥ π/4 ≈ 0.785
        sides = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
        perimeter = float(sides.sum())
        if perimeter <= 0 or 4.0 * np.pi * area / (perimeter * perimeter) < 0.15:
            return False
        # центр должен оставаться вблизи кадра шаблона
        center = quad.mean(axis=0)
        margin = 0.5 * max(self.width, self.height)
        return bool(
            -margin <= center[0] <= self.width + margin
            and -margin <= center[1] <= self.height + margin
        )

    def _maybe_add_keyframe(
        self,
        frame_index: int,
        area: float,
        inliers: int,
        descriptors: np.ndarray,
        good: list[cv2.DMatch],
        mask: np.ndarray,
        src: np.ndarray,
    ) -> bool:
        """Добавляет надёжные совпадения кадра в базу при смене масштаба или ракурса."""
        cfg = self.config
        frame_area = self.width * self.height
        if inliers < cfg.strong_inliers or area >= cfg.keyframe_area_ratio * frame_area:
            return False

        smallest = min((k.area for k in self._keyframes), default=float("inf"))
        scale_changed = area < cfg.keyframe_scale_step * smallest
        stale = (
            not self._keyframes
            or frame_index - self._keyframes[-1].frame_index > cfg.keyframe_interval
        )
        if not (scale_changed or stale):
            return False

        indices = [m.trainIdx for m, keep in zip(good, mask, strict=False) if keep][
            : cfg.keyframe_descriptors
        ]
        if len(indices) < 20:
            return False

        if len(self._keyframes) >= cfg.max_keyframes:
            largest = max(range(len(self._keyframes)), key=lambda i: self._keyframes[i].area)
            del self._keyframes[largest]
        self._keyframes.append(
            _Keyframe(
                descriptors=descriptors[indices].copy(),
                points=src[mask][: cfg.keyframe_descriptors].astype(np.float32),
                area=area,
                frame_index=frame_index,
            )
        )
        self._rebuild_database()
        return True

    def _rebuild_database(self) -> None:
        self._db_des = np.vstack([self._base_des] + [k.descriptors for k in self._keyframes])
        self._db_pts = np.vstack([self._base_pts] + [k.points for k in self._keyframes])


def _make_detector(name: str, max_features: int) -> tuple[cv2.Feature2D, int]:
    if name == "sift":
        return cv2.SIFT_create(nfeatures=max_features), cv2.NORM_L2
    if name == "orb":
        return cv2.ORB_create(nfeatures=max_features), cv2.NORM_HAMMING
    raise ValueError(f"неизвестный детектор {name!r}; ожидается 'sift' или 'orb'")


def draw_tracking(
    frame: np.ndarray,
    result: TrackResult,
    label: str,
    *,
    draw_keypoints: bool = True,
) -> np.ndarray:
    """Рисует рамку, совпавшие точки и подпись на кадре."""
    if not result.found or result.quad is None:
        return frame

    quad = np.round(result.quad).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [quad], True, (0, 255, 0), 2, cv2.LINE_AA)

    if draw_keypoints:
        for x, y in result.inlier_points:
            cv2.drawMarker(
                frame,
                (int(round(x)), int(round(y))),
                (0, 255, 0),
                cv2.MARKER_CROSS,
                5,
                1,
                cv2.LINE_AA,
            )

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, min(0.8, frame.shape[1] / 1100.0))
    thickness = max(1, int(round(scale * 2)))
    (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, thickness)
    top = result.quad[np.argmin(result.quad[:, 1])]
    x = int(round(top[0]))
    y = int(round(top[1])) - 8
    if y - text_h - baseline < 0:
        y = int(round(result.quad[:, 1].max())) + text_h + baseline + 8
    x = max(2, min(x, frame.shape[1] - text_w - 4))
    y = max(text_h + baseline + 2, min(y, frame.shape[0] - 4))
    cv2.putText(frame, label, (x, y), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, label, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return frame
