"""Collect fixed-duration, manually labelled upper-body movement sessions.

Each press of keys 1-5 starts a new CSV session for the selected movement.
The session ends automatically after --duration seconds. This is a data
collection utility only; it does not classify movements automatically.
"""
from __future__ import annotations

import argparse
import csv
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from body_movement import (
    DEFAULT_MODEL,
    LANDMARKS,
    MOVEMENT_LABELS,
    calculate_displacements,
    draw_upper_body,
    group_mean_displacement,
    mean_or_none,
    GROUPS,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "captures" / "labeled"


def build_row(
    frame_number: int,
    timestamp_ms: int,
    label_code: str,
    label_name: str,
    pose_detected: bool,
    current_points: dict[str, tuple[float, float, float]],
    displacements: dict[str, tuple[float, float, float]],
    processing_ms: float,
    fps: float,
    session_elapsed_s: float,
) -> dict[str, Any]:
    head_dx = mean_or_none([displacements[n][0] for n in GROUPS["head"] if n in displacements])
    head_dy = mean_or_none([displacements[n][1] for n in GROUPS["head"] if n in displacements])
    row: dict[str, Any] = {
        "frame": frame_number,
        "timestamp_ms": timestamp_ms,
        "session_elapsed_s": round(session_elapsed_s, 4),
        "movement_label_code": label_code,
        "movement_label": label_name,
        "pose_detected": int(pose_detected),
        "visible_landmark_count": len(current_points),
        "head_mean_dx": head_dx,
        "head_mean_dy": head_dy,
        "head_mean_displacement": group_mean_displacement(GROUPS["head"], displacements),
        "shoulder_mean_displacement": group_mean_displacement(GROUPS["shoulders"], displacements),
        "wrist_mean_displacement": group_mean_displacement(GROUPS["wrists"], displacements),
        "torso_mean_displacement": group_mean_displacement(GROUPS["torso"], displacements),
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
    return row


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rekam dataset gerakan tubuh atas per kategori dengan durasi tetap."
    )
    parser.add_argument("--camera", type=int, default=0, help="Indeks webcam (default: 0)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Lokasi file .task")
    parser.add_argument("--duration", type=float, default=15.0, help="Durasi setiap sesi dalam detik (default: 15)")
    parser.add_argument("--min-visibility", type=float, default=0.5, help="Batas visibility landmark (default: 0.5)")
    args = parser.parse_args()

    if args.duration <= 0:
        parser.error("--duration harus lebih besar dari 0")
    if not 0.0 <= args.min_visibility <= 1.0:
        parser.error("--min-visibility harus antara 0 dan 1")
    if not args.model.is_file():
        print(f"ERROR: model tidak ditemukan: {args.model}")
        return 1

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("ERROR: webcam tidak dapat dibuka. Periksa izin kamera dan indeks --camera.")
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(args.model.resolve())),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )

    # Continue repetition numbering from existing completed CSV files.
    # This avoids restarting at rep01 when the program is launched again.
    reps: dict[str, int] = {}
    for code, name in MOVEMENT_LABELS.values():
        pattern = re.compile(
            rf"^{re.escape(code)}_{re.escape(name)}_rep(\d+)_.*\.csv$"
        )
        existing_reps = []
        for existing_file in OUTPUT_DIR.glob(f"{code}_{name}_rep*.csv"):
            match = pattern.match(existing_file.name)
            if match:
                existing_reps.append(int(match.group(1)))
        reps[code] = max(existing_reps, default=0)
    session_handle = None
    session_writer = None
    session_path: Path | None = None
    session_started = 0.0
    session_frame = 0
    session_code = ""
    session_name = ""
    previous_points: dict[str, tuple[float, float, float]] = {}

    process_start = time.perf_counter()
    previous_frame_time = process_start
    last_timestamp_ms = -1
    global_frame = 0

    print("\nPENGUMPULAN DATA BODY MOVEMENT - SESI 15 DETIK")
    print("Klik jendela webcam agar menerima input keyboard.")
    print("Tekan 1-5 untuk MEMULAI satu sesi baru selama 15 detik.")
    print("Setelah selesai, tekan tombol kategori lagi untuk pengulangan berikutnya.")
    print("Nomor pengulangan dilanjutkan otomatis dari file CSV yang sudah ada.")
    print("Tekan 0 untuk membatalkan sesi yang sedang berjalan; Q/Esc untuk keluar.")
    print("Jaga posisi kamera dan pencahayaan tetap konsisten.\n")
    for key, (code, name) in MOVEMENT_LABELS.items():
        print(f"  {key} = {code} {name}")

    try:
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    print("ERROR: gagal membaca frame webcam.")
                    break

                global_frame += 1
                loop_time = time.perf_counter()
                timestamp_ms = max(int((loop_time - process_start) * 1000), last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms

                processing_start = time.perf_counter()
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                view = frame.copy()
                pose_detected = bool(result.pose_landmarks)
                current_points: dict[str, tuple[float, float, float]] = {}
                displacements: dict[str, tuple[float, float, float]] = {}
                if pose_detected:
                    current_points = draw_upper_body(view, result.pose_landmarks[0], args.min_visibility)
                    displacements = calculate_displacements(current_points, previous_points)
                    previous_points = current_points.copy()
                else:
                    previous_points = {}

                processing_ms = (time.perf_counter() - processing_start) * 1000.0
                now = time.perf_counter()
                frame_interval = max(now - previous_frame_time, 1e-9)
                fps = 1.0 / frame_interval
                previous_frame_time = now

                recording = session_handle is not None
                elapsed_s = (now - session_started) if recording else 0.0
                remaining_s = max(0.0, args.duration - elapsed_s) if recording else args.duration

                # Record only frames belonging to an explicitly started session.
                if recording and session_writer is not None:
                    session_frame += 1
                    row = build_row(
                        session_frame,
                        timestamp_ms,
                        session_code,
                        session_name,
                        pose_detected,
                        current_points,
                        displacements,
                        processing_ms,
                        fps,
                        elapsed_s,
                    )
                    session_writer.writerow(row)
                    if session_frame % 15 == 0:
                        session_handle.flush()

                status = "POSE TERDETEKSI" if pose_detected else "POSE TIDAK TERDETEKSI"
                cv2.rectangle(view, (0, 0), (view.shape[1], 190), (15, 25, 35), -1)
                cv2.putText(view, status, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                            (0, 230, 150) if pose_detected else (0, 180, 255), 2, cv2.LINE_AA)
                if recording:
                    cv2.putText(view, f"MEREKAM: {session_code} - {session_name}", (12, 57),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2, cv2.LINE_AA)
                    cv2.putText(view, f"Sisa waktu: {remaining_s:05.1f} detik | Frame sesi: {session_frame}",
                                (12, 87), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
                else:
                    cv2.putText(view, "SIAP - tekan 1/2/3/4/5 untuk mulai sesi 15 detik", (12, 57),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.53, (0, 220, 255), 2, cv2.LINE_AA)
                    cv2.putText(view, "1 Stabil | 2 Kepala L/R | 3 Kepala Atas/Bawah | 4 Tangan | 5 Badan", (12, 87),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(view, f"Landmark terlihat: {len(current_points)} | Processing: {processing_ms:.1f} ms | FPS: {fps:.1f}",
                            (12, 117), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (210, 230, 255), 1, cv2.LINE_AA)
                cv2.putText(view, "0 = Batalkan sesi aktif | Q/Esc = Keluar", (12, 147),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (210, 220, 230), 1, cv2.LINE_AA)

                cv2.imshow("Body Movement - Pengumpulan Data Berlabel", view)
                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), ord("Q"), 27):
                    if session_handle is not None:
                        session_handle.close()
                        session_handle = None
                        session_writer = None
                        if session_path and session_path.exists():
                            incomplete_path = session_path.with_name("INCOMPLETE_" + session_path.name)
                            session_path.rename(incomplete_path)
                            print(f"Sesi belum selesai; disimpan dengan penanda INCOMPLETE: {incomplete_path}")
                    break

                if key == ord("0") and session_handle is not None:
                    session_handle.close()
                    session_handle = None
                    session_writer = None
                    if session_path and session_path.exists():
                        cancelled_path = session_path.with_name("CANCELLED_" + session_path.name)
                        session_path.rename(cancelled_path)
                        print(f"Sesi dibatalkan: {cancelled_path}")
                    session_path = None
                    session_frame = 0
                    session_code = ""
                    session_name = ""
                    previous_points = {}
                    continue

                # Only allow starting a session when no session is currently active.
                if not recording and key in [ord(k) for k in MOVEMENT_LABELS]:
                    key_char = chr(key)
                    session_code, session_name = MOVEMENT_LABELS[key_char]
                    reps[session_code] += 1
                    session_frame = 0
                    session_started = time.perf_counter()
                    previous_points = {}
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"{session_code}_{session_name}_rep{reps[session_code]:02d}_{stamp}.csv"
                    session_path = OUTPUT_DIR / filename
                    fieldnames = [
                        "frame", "timestamp_ms", "session_elapsed_s", "movement_label_code",
                        "movement_label", "pose_detected", "visible_landmark_count", "head_mean_dx",
                        "head_mean_dy", "head_mean_displacement", "shoulder_mean_displacement",
                        "wrist_mean_displacement", "torso_mean_displacement", "processing_ms", "fps",
                    ]
                    for name in LANDMARKS:
                        fieldnames.extend([
                            f"{name}_x", f"{name}_y", f"{name}_visibility",
                            f"{name}_dx", f"{name}_dy", f"{name}_displacement",
                        ])
                    session_handle = session_path.open("w", newline="", encoding="utf-8-sig")
                    session_writer = csv.DictWriter(session_handle, fieldnames=fieldnames)
                    session_writer.writeheader()
                    print(f"Mulai: {session_code} {session_name}, pengulangan {reps[session_code]} — {args.duration:.0f} detik")

                # Complete the session at the requested duration.
                if session_handle is not None and (time.perf_counter() - session_started) >= args.duration:
                    session_handle.flush()
                    session_handle.close()
                    session_handle = None
                    session_writer = None
                    completed_path = session_path
                    print(f"SELESAI: {session_code} {session_name} — {session_frame} frame")
                    print(f"CSV: {completed_path}")
                    session_path = None
                    session_frame = 0
                    session_code = ""
                    session_name = ""
                    previous_points = {}

    except KeyboardInterrupt:
        print("Dihentikan oleh pengguna.")
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        return 1
    finally:
        if session_handle is not None:
            session_handle.close()
            if session_path and session_path.exists():
                incomplete_path = session_path.with_name("INCOMPLETE_" + session_path.name)
                session_path.rename(incomplete_path)
                print(f"Sesi belum selesai disimpan sebagai: {incomplete_path}")
        cap.release()
        cv2.destroyAllWindows()

    print(f"Pengumpulan data selesai. Folder output: {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
