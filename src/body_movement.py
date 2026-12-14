"""Upper-body pose tracking with MediaPipe Pose Landmarker (BlazePose).

This module visualizes upper-body landmarks and records normalized coordinates,
frame-to-frame displacement, and manual frame-level labels selected by keyboard.
Manual labels support later calibration; they are NOT automatic classifications.
Movement thresholds must still be calibrated on validation data.
"""
from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "pose_landmarker_lite.task"
CAPTURE_DIR = ROOT / "data" / "captures"

# MediaPipe Pose landmark indices (33-point model).
LANDMARKS: dict[str, int] = {
    "nose": 0,
    "left_ear": 7,
    "right_ear": 8,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
}

# Upper-body connections only, for a less cluttered view.
CONNECTIONS: tuple[tuple[str, str], ...] = (
    ("nose", "left_ear"),
    ("nose", "right_ear"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
)

GROUPS: dict[str, tuple[str, ...]] = {
    "head": ("nose", "left_ear", "right_ear"),
    "shoulders": ("left_shoulder", "right_shoulder"),
    "wrists": ("left_wrist", "right_wrist"),
    "torso": ("left_shoulder", "right_shoulder", "left_hip", "right_hip"),
}

# Manual frame-level labels. The label is changed by pressing its number key.
# These are collection labels, not automatic classifications by the model.
MOVEMENT_LABELS: dict[str, tuple[str, str]] = {
    "1": ("M01", "STABLE"),
    "2": ("M02", "HEAD_LEFT_RIGHT"),
    "3": ("M03", "HEAD_UP_DOWN"),
    "4": ("M04", "HAND_MOVEMENT"),
    "5": ("M05", "UPPER_BODY_TILT"),
}


def get_visibility(landmark: Any) -> float:
    """Return visibility when provided by the model, otherwise 1.0."""
    value = getattr(landmark, "visibility", None)
    if value is None:
        return 1.0
    return float(value)


def mean_or_none(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def draw_upper_body(
    frame: Any,
    landmarks: list[Any],
    min_visibility: float,
) -> dict[str, tuple[float, float, float]]:
    """Draw selected upper-body points and return normalized visible points."""
    height, width = frame.shape[:2]
    points: dict[str, tuple[float, float, float]] = {}

    for name, index in LANDMARKS.items():
        lm = landmarks[index]
        visibility = get_visibility(lm)
        if visibility < min_visibility:
            continue

        x = float(lm.x)
        y = float(lm.y)
        points[name] = (x, y, visibility)
        px = max(0, min(width - 1, int(x * width)))
        py = max(0, min(height - 1, int(y * height)))
        cv2.circle(frame, (px, py), 5, (0, 220, 255), -1, cv2.LINE_AA)
        cv2.putText(
            frame,
            name,
            (px + 7, py - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    for start_name, end_name in CONNECTIONS:
        if start_name not in points or end_name not in points:
            continue
        x1, y1, _ = points[start_name]
        x2, y2, _ = points[end_name]
        p1 = (int(x1 * width), int(y1 * height))
        p2 = (int(x2 * width), int(y2 * height))
        cv2.line(frame, p1, p2, (40, 210, 120), 2, cv2.LINE_AA)

    return points


def calculate_displacements(
    current: dict[str, tuple[float, float, float]],
    previous: dict[str, tuple[float, float, float]],
) -> dict[str, tuple[float, float, float]]:
    """Calculate normalized-coordinate frame-to-frame displacement."""
    values: dict[str, tuple[float, float, float]] = {}
    for name, (x, y, _visibility) in current.items():
        if name not in previous:
            continue
        prev_x, prev_y, _prev_visibility = previous[name]
        dx = x - prev_x
        dy = y - prev_y
        distance = (dx * dx + dy * dy) ** 0.5
        values[name] = (dx, dy, distance)
    return values


def group_mean_displacement(
    group_names: tuple[str, ...],
    displacements: dict[str, tuple[float, float, float]],
) -> float | None:
    values = [displacements[name][2] for name in group_names if name in displacements]
    return mean_or_none(values)


def create_csv_writer(csv_path: Path) -> tuple[Any, Any, list[str]]:
    """Create the per-frame CSV used for later inspection and calibration."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "frame",
        "timestamp_ms",
        "movement_label_code",
        "movement_label",
        "pose_detected",
        "head_mean_displacement",
        "shoulder_mean_displacement",
        "wrist_mean_displacement",
        "torso_mean_displacement",
        "processing_ms",
        "fps",
    ]
    for name in LANDMARKS:
        fieldnames.extend(
            [
                f"{name}_x",
                f"{name}_y",
                f"{name}_visibility",
                f"{name}_dx",
                f"{name}_dy",
                f"{name}_displacement",
            ]
        )
    handle = csv_path.open("w", newline="", encoding="utf-8-sig")
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    return handle, writer, fieldnames


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analisis landmark tubuh atas menggunakan MediaPipe Pose Landmarker (BlazePose)."
    )
    parser.add_argument("--camera", type=int, default=0, help="Indeks webcam; default 0")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Lokasi file .task")
    parser.add_argument(
        "--min-visibility",
        type=float,
        default=0.5,
        help="Batas visibility landmark untuk ditampilkan dan dihitung (default 0.5)",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Jangan simpan koordinat dan perpindahan ke CSV",
    )
    args = parser.parse_args()

    if not 0.0 <= args.min_visibility <= 1.0:
        parser.error("--min-visibility harus antara 0 dan 1")

    if not args.model.is_file():
        print(f"ERROR: model tidak ditemukan: {args.model}")
        print("Unduh pose_landmarker_lite.task dan simpan di folder models.")
        return 1

    # DirectShow is usually the most reliable backend for Windows webcams.
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("ERROR: webcam tidak dapat dibuka. Periksa izin kamera dan indeks --camera.")
        return 1

    # Request a practical webcam resolution; the device may choose another size.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    csv_handle = None
    csv_writer = None
    csv_path: Path | None = None
    if not args.no_csv:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = CAPTURE_DIR / f"body_movement_{stamp}.csv"
        csv_handle, csv_writer, _ = create_csv_writer(csv_path)
        print(f"CSV landmark akan disimpan di: {csv_path}")

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(args.model.resolve())),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )

    previous_points: dict[str, tuple[float, float, float]] = {}
    start_time = time.perf_counter()
    previous_frame_time = start_time
    last_timestamp_ms = -1
    frame_number = 0

    active_label_code = "UNLABELED"
    active_label = "UNLABELED"

    print("Body Movement Analysis + pelabelan manual aktif.")
    print("Pastikan kepala, bahu, siku, pergelangan tangan, dan pinggul terlihat.")
    print("Pilih label dengan tombol 1-5 sebelum melakukan gerakan.")
    print("  1 = M01 STABLE")
    print("  2 = M02 HEAD_LEFT_RIGHT")
    print("  3 = M03 HEAD_UP_DOWN")
    print("  4 = M04 HAND_MOVEMENT")
    print("  5 = M05 UPPER_BODY_TILT")
    print("  0 = UNLABELED (jeda/pergantian gerakan)")
    print("Tekan Q atau Esc pada jendela video untuk keluar.")
    print("Label dicatat manual per frame; program belum mengklasifikasikan gerakan otomatis.")

    try:
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    print("ERROR: gagal membaca frame dari webcam.")
                    break

                frame_number += 1
                loop_time = time.perf_counter()
                timestamp_ms = int((loop_time - start_time) * 1000)
                timestamp_ms = max(timestamp_ms, last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms

                processing_start = time.perf_counter()
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                view = frame.copy()
                current_points: dict[str, tuple[float, float, float]] = {}
                displacements: dict[str, tuple[float, float, float]] = {}
                pose_detected = bool(result.pose_landmarks)

                if pose_detected:
                    current_points = draw_upper_body(
                        view,
                        result.pose_landmarks[0],
                        args.min_visibility,
                    )
                    displacements = calculate_displacements(current_points, previous_points)
                    previous_points = current_points.copy()
                    status = f"POSE TERDETEKSI - {len(current_points)} landmark tubuh atas terlihat"
                else:
                    previous_points = {}
                    status = "POSE TIDAK TERDETEKSI - periksa posisi/jarak kamera"

                processing_ms = (time.perf_counter() - processing_start) * 1000.0
                elapsed = max(time.perf_counter() - previous_frame_time, 1e-9)
                fps = 1.0 / elapsed
                previous_frame_time = time.perf_counter()

                head_dx = mean_or_none([displacements[n][0] for n in GROUPS["head"] if n in displacements])
                head_dy = mean_or_none([displacements[n][1] for n in GROUPS["head"] if n in displacements])
                head_disp = group_mean_displacement(GROUPS["head"], displacements)
                shoulder_disp = group_mean_displacement(GROUPS["shoulders"], displacements)
                wrist_disp = group_mean_displacement(GROUPS["wrists"], displacements)
                torso_disp = group_mean_displacement(GROUPS["torso"], displacements)

                cv2.rectangle(view, (0, 0), (view.shape[1], 194), (15, 25, 35), -1)
                cv2.putText(view, status, (12, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.58, (0, 230, 150) if pose_detected else (0, 180, 255), 2, cv2.LINE_AA)
                cv2.putText(view, f"LABEL: {active_label_code} - {active_label}",
                            (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 220, 255), 2, cv2.LINE_AA)
                cv2.putText(view, f"Head dx/dy: {head_dx if head_dx is not None else 0:+.4f} / {head_dy if head_dy is not None else 0:+.4f}",
                            (12, 83), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(view, f"Wrist displacement: {wrist_disp if wrist_disp is not None else 0:.4f} | Torso: {torso_disp if torso_disp is not None else 0:.4f}",
                            (12, 111), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(view, f"Processing: {processing_ms:.1f} ms | FPS: {fps:.1f}",
                            (12, 139), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 230, 255), 1, cv2.LINE_AA)
                cv2.putText(view, "Keys: 1 Stable | 2 Head L/R | 3 Head U/D | 4 Hand | 5 Torso | 0 Clear | Q Quit",
                            (12, 169), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 220, 230), 1, cv2.LINE_AA)

                if csv_writer is not None:
                    row: dict[str, Any] = {
                        "frame": frame_number,
                        "timestamp_ms": timestamp_ms,
                        "movement_label_code": active_label_code,
                        "movement_label": active_label,
                        "pose_detected": int(pose_detected),
                        "head_mean_displacement": head_disp,
                        "shoulder_mean_displacement": shoulder_disp,
                        "wrist_mean_displacement": wrist_disp,
                        "torso_mean_displacement": torso_disp,
                        "processing_ms": processing_ms,
                        "fps": fps,
                    }
                    for name in LANDMARKS:
                        if name in current_points:
                            x, y, visibility = current_points[name]
                            row[f"{name}_x"] = x
                            row[f"{name}_y"] = y
                            row[f"{name}_visibility"] = visibility
                        if name in displacements:
                            dx, dy, distance = displacements[name]
                            row[f"{name}_dx"] = dx
                            row[f"{name}_dy"] = dy
                            row[f"{name}_displacement"] = distance
                    csv_writer.writerow(row)
                    if frame_number % 30 == 0:
                        csv_handle.flush()

                cv2.imshow("Body Movement Analysis - BlazePose", view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key == ord("0"):
                    active_label_code = "UNLABELED"
                    active_label = "UNLABELED"
                    print("Label dihapus; frame berikutnya diberi label UNLABELED.")
                elif chr(key) in MOVEMENT_LABELS:
                    active_label_code, active_label = MOVEMENT_LABELS[chr(key)]
                    print(f"Label aktif: {active_label_code} - {active_label}")
    except KeyboardInterrupt:
        print("Dihentikan oleh pengguna.")
    except Exception as exc:
        print(f"ERROR saat menjalankan Pose Landmarker: {type(exc).__name__}: {exc}")
        return 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if csv_handle is not None:
            csv_handle.close()
            print(f"CSV disimpan: {csv_path}")

    print("Body Movement Analysis selesai.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
