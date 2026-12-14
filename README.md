# Face Recognition & Body Movement Analysis — Psikotes Rekrutmen

Proyek ini merupakan prototipe penelitian untuk mengimplementasikan **Face Recognition** dan **Body Movement Analysis** pada proses psikotes rekrutmen menggunakan webcam.

Pengembangan dilakukan melalui dua pipeline yang terpisah:

1. **Face Recognition** untuk memverifikasi identitas peserta dengan membandingkan wajah saat sesi berlangsung terhadap wajah referensi yang telah didaftarkan.
2. **Body Movement Analysis** untuk mendeteksi pose tubuh bagian atas, mencatat koordinat landmark, dan menganalisis perpindahan gerakan antar-frame.

> **Status proyek:** tahap prototipe dan pengumpulan data. Klasifikasi otomatis lima kategori gerakan, kalibrasi threshold, evaluasi formal, serta integrasi kedua pipeline belum dianggap selesai sampai pengujian dilakukan.

## Teknologi

| Teknologi | Fungsi |
|---|---|
| Python 3.14 | Bahasa pemrograman |
| [DeepFace](https://github.com/serengil/deepface) | Antarmuka pipeline face recognition |
| [RetinaFace](https://github.com/serengil/retinaface) | Deteksi wajah |
| [ArcFace](https://github.com/serengil/deepface) | Ekstraksi embedding wajah |
| Cosine Similarity | Pengukuran kemiripan embedding wajah |
| [MediaPipe Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) | Estimasi pose tubuh |
| BlazePose | Model estimasi pose yang digunakan oleh Pose Landmarker |
| [OpenCV](https://opencv.org/) | Akses webcam dan visualisasi |
| NumPy | Pengolahan data numerik dan embedding |
| CSV | Penyimpanan hasil pengamatan dan dataset gerakan |

## Fitur

- Pendaftaran wajah referensi peserta menggunakan webcam.
- Verifikasi wajah berkala dengan interval yang dapat diatur.
- Deteksi pose tubuh atas menggunakan MediaPipe Pose Landmarker.
- Pencatatan koordinat landmark, visibility, perpindahan koordinat, waktu pemrosesan, dan FPS.
- Pengumpulan dataset gerakan per sesi dengan durasi tetap dan label manual.
- Penyimpanan hasil pengumpulan gerakan ke file CSV terpisah.

## Persyaratan Sistem

- Windows 10/11 64-bit.
- Python 3.14.x dan Python Launcher (`py`).
- Git.
- Webcam.
- Koneksi internet untuk instalasi dependency dan mengunduh model Pose Landmarker.

> Catatan: petunjuk instalasi di bawah menggunakan PowerShell pada Windows. Pipeline Face Recognition dan Body Movement Analysis dipasang pada **virtual environment yang berbeda** agar dependency OpenCV dari kedua library tidak saling bertabrakan.

## Cara Instalasi

### 1. Clone repository

Ganti `USERNAME` dan `NAMA-REPOSITORY` dengan alamat repository GitHub milikmu.

```powershell
git clone https://github.com/pocongngesottt/proctor.git
cd proctor
```

### 2. Instalasi Face Recognition

Buat virtual environment khusus Face Recognition:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Instal dependency:

```powershell
python -m pip install -r requirements.txt
```

DeepFace dapat memasang paket OpenCV headless sebagai dependency. Untuk menjalankan tampilan webcam menggunakan `cv2.imshow`, gunakan build OpenCV yang mendukung GUI:

```powershell
python -m pip uninstall opencv-contrib-python-headless -y
python -m pip install opencv-contrib-python
```

Verifikasi instalasi:

```powershell
python -c "import cv2; from deepface import DeepFace; print('OpenCV:', cv2.__version__); print('DeepFace: OK')"
```

Jika PowerShell menolak aktivasi virtual environment karena kebijakan eksekusi skrip, izinkan hanya untuk sesi terminal yang sedang digunakan:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Instalasi Body Movement Analysis

Nonaktifkan environment Face Recognition terlebih dahulu:

```powershell
deactivate
```

Buat virtual environment terpisah untuk MediaPipe:

```powershell
py -3.14 -m venv .venv-pose
.\.venv-pose\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Instal dependency MediaPipe:

```powershell
python -m pip install -r requirements-pose.txt
python -m pip check
```

Verifikasi OpenCV dan MediaPipe:

```powershell
python -c "import cv2, mediapipe as mp; print('OpenCV:', cv2.__version__); print('MediaPipe:', mp.__version__)"
```

### 4. Unduh model Pose Landmarker

Pastikan `.venv-pose` aktif dan terminal berada di root folder repository. Jalankan:

```powershell
.\download_pose_model.ps1
```

Model akan disimpan di:

```text
models/pose_landmarker_lite.task
```

Apabila PowerShell menolak menjalankan file `.ps1` karena kebijakan eksekusi, jalankan perintah berikut pada sesi PowerShell saat ini, lalu ulangi pengunduhan:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\download_pose_model.ps1
```

## Menjalankan Aplikasi

### A. Face Recognition

Aktifkan virtual environment Face Recognition:

```powershell
.\.venv\Scripts\Activate.ps1
```

#### 1. Mendaftarkan wajah referensi

Gunakan ID atau kode peserta, bukan nama lengkap:

```powershell
python .\src\capture_reference.py --participant P001
```

Arahkan wajah ke webcam. Tekan `S` untuk menyimpan wajah referensi atau `Esc` untuk membatalkan.

File referensi disimpan pada `data/reference/`:

- `P001.npy` — embedding wajah ArcFace.
- `P001.jpg` — citra wajah referensi.
- `P001.json` — metadata pendaftaran.

#### 2. Menjalankan verifikasi berkala

Contoh interval verifikasi 5 detik:

```powershell
python .\src\verify_webcam.py --participant P001 --interval 5
```

Pilihan interval lain:

```powershell
python .\src\verify_webcam.py --participant P001 --interval 10
python .\src\verify_webcam.py --participant P001 --interval 30
```

Pada tahap awal, program hanya menampilkan skor Cosine Similarity. **Threshold tidak ditetapkan secara sembarang** dan harus ditentukan melalui data pengembangan/validasi sebelum digunakan untuk keputusan cocok atau tidak cocok.

Jika threshold hasil kalibrasi sudah tersedia, parameter dapat diberikan seperti berikut:

```powershell
python .\src\verify_webcam.py --participant P001 --interval 5 --threshold NILAI_THRESHOLD_HASIL_KALIBRASI
```

Tekan `Q` untuk keluar.

### B. Body Movement Analysis

Aktifkan virtual environment MediaPipe:

```powershell
.\.venv-pose\Scripts\Activate.ps1
```

#### 1. Menjalankan deteksi pose langsung

```powershell
python .\src\body_movement.py --camera 0
```

Program menampilkan landmark tubuh bagian atas dan mencatat koordinat serta perpindahan antar-frame ke CSV. Pastikan kepala, bahu, siku, pergelangan tangan, dan area pinggul yang diperlukan terlihat di dalam frame.

Tekan `Q` atau `Esc` untuk keluar.

#### 2. Mengumpulkan dataset gerakan berlabel

Gunakan program pengumpulan data per sesi:

```powershell
python .\src\collect_movement_data.py --camera 0 --duration 15
```

Setiap tombol kategori memulai satu sesi rekaman baru. Durasi default adalah 15 detik dan dapat diubah melalui argumen `--duration`.

| Tombol | Kode | Label | Aktivitas |
|---|---|---|---|
| `1` | M01 | STABLE | Duduk stabil menghadap kamera |
| `2` | M02 | HEAD_LEFT_RIGHT | Menoleh ke kiri dan kanan |
| `3` | M03 | HEAD_UP_DOWN | Menunduk dan mengangkat kepala |
| `4` | M04 | HAND_MOVEMENT | Menggerakkan tangan/lengan |
| `5` | M05 | UPPER_BODY_TILT | Memiringkan atau menggeser posisi tubuh atas |
| `0` | — | — | Membatalkan sesi yang sedang berjalan |
| `Q` / `Esc` | — | — | Keluar dari program |

**Penting:** klik jendela webcam agar input keyboard diterima. Setelah satu sesi selesai, tekan tombol kategori lagi untuk pengulangan berikutnya. Program melanjutkan nomor pengulangan berdasarkan file CSV yang sudah ada.

CSV hasil pengumpulan disimpan di:

```text
data/captures/labeled/
```

Setiap sesi disimpan sebagai file terpisah, misalnya:

```text
M01_STABLE_rep01_YYYYMMDD_HHMMSS.csv
M02_HEAD_LEFT_RIGHT_rep01_YYYYMMDD_HHMMSS.csv
M03_HEAD_UP_DOWN_rep01_YYYYMMDD_HHMMSS.csv
M04_HAND_MOVEMENT_rep01_YYYYMMDD_HHMMSS.csv
M05_UPPER_BODY_TILT_rep01_YYYYMMDD_HHMMSS.csv
```

Label dalam program ini adalah **label manual dari operator**, bukan hasil klasifikasi otomatis. Rekaman perlu diperiksa untuk memastikan aktivitas yang dilakukan sesuai dengan labelnya dan landmark penting terlihat.

## Struktur Direktori

```text
NAMA-REPOSITORY/
├── data/
│   ├── reference/              # Embedding dan citra referensi wajah (lokal)
│   └── captures/
│       └── labeled/             # CSV pengumpulan gerakan (lokal)
├── models/
│   └── pose_landmarker_lite.task  # Diunduh melalui script PowerShell
├── src/
│   ├── capture_reference.py
│   ├── face_pipeline.py
│   ├── verify_webcam.py
│   ├── body_movement.py
│   └── collect_movement_data.py
├── .gitignore
├── download_pose_model.ps1
├── requirements.txt
├── requirements-pose.txt
└── README.md
```

## Dependency dan Virtual Environment

Gunakan environment sesuai pipeline yang akan dijalankan:

| Virtual environment | Pipeline | Dependency utama |
|---|---|---|
| `.venv` | Face Recognition | DeepFace dan OpenCV GUI |
| `.venv-pose` | Body Movement Analysis | MediaPipe dan OpenCV GUI |

Jangan memasang dependency kedua pipeline ke satu environment tanpa memeriksa kompatibilitas paket OpenCV. Kedua distribusi OpenCV menggunakan namespace Python `cv2` yang sama.

## Catatan Penelitian dan Batasan

- RetinaFace digunakan untuk deteksi wajah, sedangkan ArcFace menghasilkan embedding wajah.
- Cosine Similarity digunakan untuk membandingkan embedding wajah; Cosine Similarity bukan model Deep Learning.
- MediaPipe Pose Landmarker menghasilkan estimasi landmark pose. Perpindahan koordinat antar-frame belum dengan sendirinya membuktikan suatu perilaku atau kecurangan.
- Program pengumpulan data gerakan saat ini menggunakan label manual. Klasifikasi otomatis lima kategori masih memerlukan definisi operasional, kalibrasi parameter, dan evaluasi dengan data terpisah.
- Threshold verifikasi wajah harus dikalibrasi menggunakan data validasi. Jangan menggunakan nilai threshold asumsi sebagai hasil penelitian.
- Sistem ini merupakan alat bantu pemantauan dan penelitian, bukan penentu otomatis bahwa peserta melakukan kecurangan.
- Hasil akurasi, F1-score, FMR/FNMR, FPS, atau latency formal hanya boleh dilaporkan setelah eksperimen dan evaluasi benar-benar dilakukan.

## Privasi dan Keamanan Data

Data wajah, embedding wajah, serta rekaman/CSV pose dapat mengandung informasi pribadi atau biometrik. Pastikan pengumpulan dilakukan dengan persetujuan dan sesuai ketentuan institusi.

**Jangan mengunggah data peserta ke repository publik.** Folder `data/reference/` dan `data/captures/` telah diatur untuk diabaikan oleh Git melalui `.gitignore`. Periksa kembali `git status` sebelum melakukan commit atau push.

## Kontributor

- **Muhamad Fahri Salam** — Developer / Researcher

## Lisensi

Belum ditentukan. Tambahkan file `LICENSE` apabila repository akan didistribusikan secara terbuka.
