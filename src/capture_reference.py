"""Capture an enrollment face and save its ArcFace embedding."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np

from face_pipeline import extract_embedding

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DIR = ROOT / "data" / "reference"


def main() -> int:
    parser = argparse.ArgumentParser(description="Pendaftaran wajah referensi peserta")
    parser.add_argument("--participant", required=True, help="ID/kode peserta, bukan nama lengkap")
    parser.add_argument("--camera", type=int, default=0, help="Index webcam, default 0")
    args = parser.parse_args()

    participant = "".join(ch for ch in args.participant if ch.isalnum() or ch in "-_ ").strip()
    if not participant:
        parser.error("ID peserta tidak valid.")

    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("ERROR: Webcam tidak dapat dibuka. Periksa izin kamera atau --camera.")
        return 1

    print("Arahkan wajah ke webcam. Tekan S untuk mendaftarkan frame, ESC untuk batal.")
    saved = False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: Gagal membaca frame dari webcam.")
                return 1

            preview = frame.copy()
            cv2.putText(preview, "S: simpan wajah | ESC: keluar", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 230, 255), 2)
            cv2.imshow("Pendaftaran Face Recognition", preview)
            key = cv2.waitKey(1) & 0xFF

            if key == 27:
                break
            if key == ord("s"):
                try:
                    embedding, metadata = extract_embedding(frame)
                    embedding_path = REFERENCE_DIR / f"{participant}.npy"
                    image_path = REFERENCE_DIR / f"{participant}.jpg"
                    metadata_path = REFERENCE_DIR / f"{participant}.json"

                    np.save(embedding_path, embedding)
                    if not cv2.imwrite(str(image_path), frame):
                        raise OSError("Gagal menyimpan citra referensi.")
                    metadata_payload = {
                        "participant_id": participant,
                        "created_at_utc": datetime.now(timezone.utc).isoformat(),
                        "model": "ArcFace",
                        "detector": "RetinaFace",
                        "embedding_dimensions": int(embedding.shape[0]),
                        "face_metadata": metadata,
                    }
                    metadata_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")
                    print(f"BERHASIL: referensi tersimpan di {embedding_path}")
                    saved = True
                    break
                except Exception as exc:  # surface the reason, but don't label it as mismatch
                    print(f"Belum dapat mendaftarkan wajah: {type(exc).__name__}: {exc}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0 if saved else 1


if __name__ == "__main__":
    raise SystemExit(main())
