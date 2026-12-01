# 👟 Klasifikasi Citra Sepatu Pada Laboratorium (Docker & Flask Microservice)

Sistem klasifikasi kerapian citra sepatu di laboratorium (**Rapi** vs. **Berantakan**) menggunakan model **Support Vector Machine (SVM RBF)**, ekstraksi fitur *Computer Vision* multimodal, backend **Flask (Single Port 5000)**, dan kontainerisasi **Docker & Docker Compose** (port host **8005**).

---

## 📁 Struktur Direktori Project `klasifikasi-citra/`

```text
klasifikasi-citra/
├── .dockerignore               # Pengecualian file saat build Docker image
├── .gitignore                  # Pengecualian file cache/environment Git
├── Dockerfile                  # Spesifikasi build container (Python 3.12-slim + OpenCV)
├── docker-compose.yml          # Konfigurasi orkestrasi container (Port 8005:5000)
├── requirements.txt            # Dependensi Python: Flask, OpenCV, Scikit-Image, Scikit-Learn
├── app.py                      # Backend Flask: Ekstraksi fitur CV, inferensi SVM, REST API
├── templates/
│   └── index.html              # Dashboard web: Upload, Kamera Browser, Sampel Dataset, Visualisasi
├── hasil/
│   └── model_svm_ruangan.joblib # Model produksi akhir SVM RBF + StandardScaler
├── model_metrics.json          # Rekapitulasi metrik evaluasi model dari notebook
├── Klasifikasi.ipynb           # Notebook riset, ekstraksi fitur, seleksi fitur, & evaluasi
├── data-1/                     # Dataset kurasi 320 citra (160 rapi, 160 berantakan)
└── README.md                   # Dokumentasi arsitektur dan panduan deployment
```

---

## 🐳 Arsitektur Deployment Docker

1. **Single Port Container (`5000`) -> Host Port `8084`:**
   - Seluruh layanan dashboard HTML/CSS/JS serta REST API (`/api/status`, `/api/samples`, `/api/classify`) berjalan melalui satu port HTTP terpadu (`8084:5000`).
2. **Base Image Minimal (`python:3.12-slim`):**
   - Menggunakan `opencv-python-headless` beserta dependensi sistem ringan (`libgl1`, `libglib2.0-0`, `curl`).
3. **Multi-Mode Input Gambar:**
   - **Unggah File:** Drag & drop atau pilih gambar JPG/JPEG/PNG.
   - **Kamera Browser (WebRTC):** Ambil foto langsung dari kamera perangkat melalui browser.
   - **Sampel Dataset (`data-1`):** Uji langsung menggunakan citra kurasi dari kelas `rapi` maupun `berantakan`.

---

## 🚀 Panduan Menjalankan dengan Docker

```bash
# 1. Masuk ke direktori project
cd klasifikasi-citra

# 2. Build dan jalankan container
docker compose up --build -d
```

Akses aplikasi melalui browser:
```text
http://localhost:8084
```

Untuk menghentikan container:
```bash
docker compose down
```

---

## 💻 Menjalankan Secara Lokal (Tanpa Docker)

```bash
cd klasifikasi-citra
pip install -r requirements.txt
python app.py
```

Akses di browser melalui `http://localhost:5000`.

---

## 🔬 Pipeline Fitur & Ringkasan Evaluasi

- **Dataset:** `data-1` berisi **320 citra** seimbang (`160` rapi, `160` berantakan), split 80% latih (256) : 20% uji (64).
- **Ekstraksi Fitur Multimodal (256×256 px):**
  - Warna: RGB Moments, HSV Moments, CIELAB Moments
  - Tekstur: GLCM (Energy, Contrast, Correlation, Homogeneity, Entropy) & LBP
  - Struktur Fisik & Spasial: Canny Edge Density, Analisis Kontur, Spatial Bands (Atas/Tengah/Bawah), dan ORB Keypoints
- **Performa Model (dari `Klasifikasi.ipynb`):**
  - **SVM (RBF Kernel):** Train `97.66%` | Test `87.50%` (`89.06%` dengan 25 fitur terpilih ANOVA) | 5-Fold CV `81.25%` | F1-Score `0.89`
  - **Voting Classifier (SVM + RF + GB):** Train `99.61%` | Test `89.06%` | 5-Fold CV `81.88%`
