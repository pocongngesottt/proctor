"""Periodic webcam verification against a saved reference embedding."""
from __future__ import annotations

import argparse
import time
from pathlib import Path
import cv2
import numpy as np

from face_pipeline import extract_embedding, cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DIR = ROOT / "data" / "reference"


def main() -> int:
    parser = argparse.ArgumentParser(description="Verifikasi wajah berkala melalui webcam")
    parser.add_argument("--participant", required=True, help="ID peserta yang sudah didaftarkan")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--interval", type=float, default=5.0,
                        help="Interval verifikasi dalam detik; contoh 5, 10, atau 30")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Threshold cosine similarity hasil kalibrasi data validasi. Kosong = tampilkan skor saja.")
    args = parser.parse_args()

    if args.interval <= 0:
        parser.error("--interval harus lebih besar dari 0")
    if args.threshold is not None and not -1.0 <= args.threshold <= 1.0:
        parser.error("--threshold harus berada pada rentang -1 sampai 1")

    participant = "".join(ch for ch in args.participant if ch.isalnum() or ch in "-_ ").strip()
    ref_path = REFERENCE_DIR / f"{participant}.npy"
    if not ref_path.exists():
        print(f"ERROR: referensi tidak ditemukan: {ref_path}")
        print("Jalankan capture_reference.py terlebih dahulu.")
        return 1

    reference = np.load(ref_path).astype(np.float32)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("ERROR: Webcam tidak dapat dibuka. Periksa izin kamera atau --camera.")
        return 1

    next_check = 0.0
    displayed_status = "MENUNGGU VERIFIKASI"
    displayed_score: float | None = None

    print(f"Verifikasi berkala aktif. Interval={args.interval:g}s. Tekan Q untuk keluar.")
    if args.threshold is None:
        print("Threshold belum diberikan: sistem hanya menampilkan skor, belum memutuskan cocok/tidak cocok.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: Gagal membaca frame dari webcam.")
                return 1

            now = time.monotonic()
            if now >= next_check:
                start = time.perf_counter()
                displayed_score = None
                try:
                    current, _ = extract_embedding(frame)
                    displayed_score = cosine_similarity(reference, current)
                    if args.threshold is None:
                        displayed_status = "SKOR TERHITUNG - THRESHOLD BELUM DIKALIBRASI"
                    elif displayed_score >= args.threshold:
                        displayed_status = "WAJAH SESUAI REFERENSI"
                    else:
                        displayed_status = "WAJAH TIDAK SESUAI REFERENSI"
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    score_text = f"Cosine Similarity: {displayed_score:.4f}"
                    print(f"{displayed_status} | {score_text} | {elapsed_ms:.1f} ms")
                except ValueError as exc:
                    displayed_status = "WAJAH TIDAK TERDETEKSI / KUALITAS TIDAK MEMADAI"
                    print(f"{displayed_status} | {type(exc).__name__}: {exc}")
                except Exception as exc:
                    displayed_status = "KESALAHAN PEMROSESAN"
                    print(f"{displayed_status} | {type(exc).__name__}: {exc}")
                next_check = now + args.interval

            view = frame.copy()
            cv2.putText(view, displayed_status[:65], (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.58, (0, 220, 255), 2, cv2.LINE_AA)
            if displayed_score is not None:
                cv2.putText(view, f"Cosine Similarity: {displayed_score:.4f}", (12, 56),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 220, 255), 2, cv2.LINE_AA)
            cv2.putText(view, f"Interval: {args.interval:g}s | Q: keluar", (12, 84),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("Face Recognition - Psikotes", view)

            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
