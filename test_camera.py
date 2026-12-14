
import cv2

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Kamera gagal dibuka.")
    raise SystemExit(1)

print("Kamera berhasil dibuka.")
print("Tekan Q untuk keluar.")

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Frame kamera gagal dibaca.")
            break

        cv2.imshow("Tes Webcam - Computer Vision", frame)

        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Kamera ditutup.")
