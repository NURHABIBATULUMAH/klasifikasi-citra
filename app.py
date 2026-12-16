"""
==============================================================================
Klasifikasi Citra Sepatu Pada Laboratorium (Flask + SVM RBF)
==============================================================================
Arsitektur:
- Backend: Flask REST API & Web Dashboard (Single Port 5000)
- Machine Learning: SVM (RBF Kernel) + StandardScaler (Multimodal CV Features)
- Input: Unggah Gambar, Kamera Browser (WebRTC), atau Sampel Dataset (data-1)
- Visualisasi: Zona Spasial, Canny Edge, Kontur Objek, dan ORB Keypoints
==============================================================================
"""

import base64
import importlib.util
import io
import ipaddress
import json
import logging
import os
import threading
import time
import urllib.parse
import urllib.request
import warnings

import cv2
import joblib
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from PIL import Image
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("KlasifikasiCitraApp")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # Maksimal 25 MB per unggahan

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hasil", "model_svm_ruangan.joblib")
DATA_DIR = os.path.join(BASE_DIR, "data-1")
METRICS_PATH = os.path.join(BASE_DIR, "model_metrics.json")
SIZE = 256
VALID_CLASSES = ("rapi", "berantakan")
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png")

# --- ESP32-CAM (opsional) -------------------------------------------------------
# Mode ini mengambil foto dari ESP32-CAM lewat backend (menghindari CORS). ESP32 hanya
# terjangkau dari laptop yang satu Wi-Fi dengannya, jadi mode ini hanya aktif kalau app
# dijalankan lokal. Di dalam Docker (server publik) otomatis MATI, kecuali ESP32_PROXY=1
# (di server, ESP32 dijangkau lewat link tunnel, lihat ESP32_TUNNEL_HOSTS).
ESP32_DEFAULT_URL = os.environ.get("ESP32_URL", "http://192.168.4.1")
ESP32_PROXY = os.environ.get("ESP32_PROXY", "0" if os.path.exists("/.dockerenv") else "1") == "1"
ESP32_MAX_BYTES = 5 * 1024 * 1024

# --- YOLO Trigger Orang (opsional, untuk sensor kehadiran orang) ---------------
YOLO_MODEL_PATH = os.environ.get("YOLO_MODEL", os.path.join(BASE_DIR, "hasil", "yolov8n.pt"))
YOLO_PERSON_CONF = float(os.environ.get("YOLO_PERSON_CONF", "0.45"))
YOLO_IMGSZ = int(os.environ.get("YOLO_IMGSZ", "320"))

_yolo_lock = threading.Lock()
_yolo_model = None
_yolo_error = None


def is_yolo_installed():
    return importlib.util.find_spec("ultralytics") is not None


def get_yolo_model():
    """Muat model YOLO (lazy load + thread-safe) hanya saat mode trigger dipakai."""
    global _yolo_model, _yolo_error
    if _yolo_model is not None:
        return _yolo_model
    with _yolo_lock:
        if _yolo_model is not None:
            return _yolo_model
        if _yolo_error is not None:
            raise RuntimeError(_yolo_error)
        try:
            os.environ.setdefault("YOLO_OFFLINE", "True")
            os.environ.setdefault("ULTRALYTICS_OFFLINE", "True")
            from ultralytics import YOLO
            os.makedirs(os.path.dirname(YOLO_MODEL_PATH), exist_ok=True)
            model = YOLO(YOLO_MODEL_PATH)
            # Warmup 1x frame kecil supaya request kamera pertama langsung cepat
            dummy = np.zeros((240, 320, 3), dtype=np.uint8)
            model.predict(dummy, classes=[0], conf=YOLO_PERSON_CONF, imgsz=YOLO_IMGSZ, verbose=False)
            _yolo_model = model
            logger.info("Model YOLO siap & warmed-up dari %s", YOLO_MODEL_PATH)
            return _yolo_model
        except Exception as exc:
            _yolo_error = (
                f"YOLO gagal dimuat ({exc}). Pastikan paket 'ultralytics' terpasang "
                "dan model dapat diakses."
            )
            logger.error(_yolo_error)
            raise RuntimeError(_yolo_error) from exc


def detect_person_yolo(bgr, conf=YOLO_PERSON_CONF):
    """Deteksi class 'person' (COCO ID 0) pada citra BGR. Mengembalikan jumlah & kotak ternormalisasi."""
    model = get_yolo_model()
    h, w = bgr.shape[:2]
    with _yolo_lock:
        results = model.predict(
            bgr,
            classes=[0],
            conf=conf,
            imgsz=YOLO_IMGSZ,
            verbose=False,
        )
    boxes = []
    max_conf = 0.0
    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
        xyxy_list = results[0].boxes.xyxy.cpu().tolist()
        conf_list = results[0].boxes.conf.cpu().tolist()
        for (x1, y1, x2, y2), c in zip(xyxy_list, conf_list):
            c_val = float(c)
            if c_val > max_conf:
                max_conf = c_val
            boxes.append({
                "x1": round(max(0.0, min(1.0, x1 / max(w, 1))), 4),
                "y1": round(max(0.0, min(1.0, y1 / max(h, 1))), 4),
                "x2": round(max(0.0, min(1.0, x2 / max(w, 1))), 4),
                "y2": round(max(0.0, min(1.0, y2 / max(h, 1))), 4),
                "conf": round(c_val, 3),
            })
    return {
        "has_person": len(boxes) > 0,
        "person_count": len(boxes),
        "max_conf": round(max_conf, 3),
        "boxes": boxes,
    }


# ------------------------------------------------------------------------------
# 1. Load ML Model & Metrics
# ------------------------------------------------------------------------------
def load_ml_artifacts():
    model = None
    metrics = {
        "svm": {
            "model_name": "Support Vector Machine (SVM RBF)",
            "cv_score": 0.8125,
            "train_accuracy": 0.9766,
            "test_accuracy": 0.875,
            "test_accuracy_selected_25": 0.8906,
            "f1_score": 0.8906,
            "dataset_size": 320,
            "input_resolution": "256x256",
        }
    }

    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            logger.info("Model SVM berhasil dimuat dari %s", MODEL_PATH)
        except Exception as exc:
            logger.error("Gagal memuat model SVM: %s", exc)
    else:
        logger.warning("File model tidak ditemukan: %s", MODEL_PATH)

    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        except Exception as exc:
            logger.warning("Gagal membaca model_metrics.json: %s", exc)

    return model, metrics


svm_model, model_metrics = load_ml_artifacts()


def list_sample_images(data_dir, limit_per_class=12):
    samples = []
    if not os.path.isdir(data_dir):
        return samples
    for cls_name in VALID_CLASSES:
        cls_dir = os.path.join(data_dir, cls_name)
        if not os.path.isdir(cls_dir):
            continue
        files = sorted(
            f for f in os.listdir(cls_dir)
            if f.lower().endswith(VALID_EXTENSIONS)
        )[:limit_per_class]
        for fname in files:
            samples.append({
                "id": f"{cls_name}/{fname}",
                "class": cls_name,
                "filename": fname,
                "label": f"[{cls_name.upper()}] {fname}",
                "url": f"/api/sample-image/{cls_name}/{fname}",
            })
    return samples


# ------------------------------------------------------------------------------
# 2. Ekstraksi Fitur Multimodal & Visualisasi Computer Vision
# ------------------------------------------------------------------------------
def extract_features_from_bgr(bgr, with_visuals=True):
    bgr = cv2.resize(bgr, (SIZE, SIZE))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

    feats = {}
    for i, c in enumerate(["B", "G", "R"]):
        ch = bgr[:, :, i].astype(float)
        feats[f"mean_{c}"] = float(ch.mean())
        feats[f"std_{c}"] = float(ch.std())
        feats[f"skew_{c}"] = float(skew(ch.ravel()))

    for i, c in enumerate(["H", "S", "V"]):
        ch = hsv[:, :, i].astype(float)
        feats[f"mean_hsv_{c}"] = float(ch.mean())
        feats[f"std_hsv_{c}"] = float(ch.std())
        feats[f"skew_hsv_{c}"] = float(skew(ch.ravel()))

    for i, c in enumerate(["L", "A", "B_lab"]):
        ch = lab[:, :, i].astype(float)
        feats[f"mean_lab_{c}"] = float(ch.mean())
        feats[f"std_lab_{c}"] = float(ch.std())

    g_64 = (gray // 4).astype(np.uint8)
    P = graycomatrix(
        g_64, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=64, symmetric=True, normed=True,
    )
    feats["glcm_energy"] = float(graycoprops(P, "energy").mean())
    feats["glcm_contrast"] = float(graycoprops(P, "contrast").mean())
    feats["glcm_corr"] = float(graycoprops(P, "correlation").mean())
    feats["glcm_homog"] = float(graycoprops(P, "homogeneity").mean())
    p = P.mean(axis=(2, 3))
    p = p[p > 0]
    feats["glcm_entropy"] = float(-(p * np.log2(p)).sum())

    edges_low = cv2.Canny(gray, 30, 100)
    edges_mid = cv2.Canny(gray, 50, 150)
    feats["edge_density_low"] = float(np.count_nonzero(edges_low) / (SIZE * SIZE))
    feats["edge_density_mid"] = float(np.count_nonzero(edges_mid) / (SIZE * SIZE))

    contours, _ = cv2.findContours(edges_mid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    feats["num_contours"] = int(len(contours))
    areas = [cv2.contourArea(cnt) for cnt in contours]
    feats["contour_area_mean"] = float(np.mean(areas)) if len(areas) > 0 else 0.0
    feats["contour_area_std"] = float(np.std(areas)) if len(areas) > 0 else 0.0

    h_third = SIZE // 3
    top_e = edges_mid[:h_third, :]
    mid_e = edges_mid[h_third:2 * h_third, :]
    bot_e = edges_mid[2 * h_third:, :]
    feats["edge_density_top"] = float(np.count_nonzero(top_e) / (SIZE * h_third))
    feats["edge_density_mid"] = float(np.count_nonzero(mid_e) / (SIZE * h_third))
    feats["edge_density_bot"] = float(np.count_nonzero(bot_e) / (SIZE * h_third))
    feats["clutter_ratio_bot_top"] = float((feats["edge_density_bot"] + 1e-4) / (feats["edge_density_top"] + 1e-4))
    feats["clutter_ratio_mid_top"] = float((feats["edge_density_mid"] + 1e-4) / (feats["edge_density_top"] + 1e-4))

    orb = cv2.ORB_create(nfeatures=1000)
    kp = orb.detect(gray, None)
    feats["num_keypoints_total"] = int(len(kp))
    bot_kp = [k for k in kp if k.pt[1] >= SIZE // 2]
    top_kp = [k for k in kp if k.pt[1] < SIZE // 2]
    feats["num_keypoints_bottom"] = int(len(bot_kp))
    feats["kp_ratio_bottom"] = float(len(bot_kp) / (len(kp) + 1e-5))

    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    feats["lbp_mean"] = float(lbp.mean())
    feats["lbp_std"] = float(lbp.std())

    if not with_visuals:
        return feats, None

    rgb_resized = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    contour_vis = (rgb_resized.astype(np.float32) * 0.55).astype(np.uint8)
    cv2.drawContours(contour_vis, contours, -1, (56, 189, 248), 1)

    orb_vis = cv2.drawKeypoints(
        rgb_resized, top_kp, None, color=(16, 185, 129), flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT
    )
    orb_vis = cv2.drawKeypoints(
        orb_vis, bot_kp, None, color=(249, 115, 22), flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT
    )
    cv2.line(orb_vis, (0, SIZE // 2), (SIZE, SIZE // 2), (255, 255, 255), 1)

    visuals = {
        "rgb": rgb_resized,
        "zones": draw_spatial_zones(rgb_resized),
        "edges": edges_mid,
        "contours": contour_vis,
        "orb": orb_vis,
    }
    return feats, visuals


def draw_spatial_zones(rgb_img):
    annotated = rgb_img.copy()
    h_third = SIZE // 3
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (SIZE, h_third), (14, 165, 233), -1)
    cv2.rectangle(overlay, (0, h_third), (SIZE, 2 * h_third), (234, 179, 8), -1)
    cv2.rectangle(overlay, (0, 2 * h_third), (SIZE, SIZE), (249, 115, 22), -1)
    annotated = cv2.addWeighted(overlay, 0.14, annotated, 0.86, 0)

    cv2.line(annotated, (0, h_third), (SIZE, h_third), (56, 189, 248), 2)
    cv2.line(annotated, (0, 2 * h_third), (SIZE, 2 * h_third), (249, 115, 22), 2)
    cv2.putText(annotated, "ZONA ATAS", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (224, 242, 254), 1, cv2.LINE_AA)
    cv2.putText(annotated, "ZONA TENGAH", (8, h_third + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (254, 249, 195), 1, cv2.LINE_AA)
    cv2.putText(annotated, "ZONA BAWAH", (8, 2 * h_third + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 237, 213), 1, cv2.LINE_AA)
    return annotated


def array_to_data_url(img_arr):
    if img_arr.ndim == 2:
        pil_img = Image.fromarray(img_arr, mode="L")
    else:
        pil_img = Image.fromarray(img_arr, mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def predict_from_features(model, feats):
    if model is None:
        raise FileNotFoundError(f"Model belum dimuat dari: {MODEL_PATH}")

    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is not None:
        x = np.array([[feats[name] for name in feature_names]], dtype=np.float64)
    else:
        x = np.array([list(feats.values())], dtype=np.float64)

    # Kanal warna yang seragam (frame gelap/terang/polos) membuat skewness = NaN dan SVC error.
    # Skewness kanal seragam secara matematis 0, jadi NaN/inf diganti 0 supaya tidak crash.
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names")
        pred_label = str(model.predict(x)[0])
        probas = model.predict_proba(x)[0]

    proba_dict = {str(cls): float(proba) for cls, proba in zip(model.classes_, probas)}
    return pred_label, proba_dict


def build_recommendations(pred_label, feats):
    tips = []
    if pred_label == "rapi":
        tips.append("Penataan sepatu di area laboratorium terdeteksi rapi dengan kepadatan tepi dan kontur terkendali.")
        if feats["clutter_ratio_bot_top"] > 1.8:
            tips.append("Area bawah memiliki detail sedikit lebih padat dibanding bagian atas — pastikan sepatu tetap sejajar di rak.")
        else:
            tips.append("Keseimbangan visual antara area atas dan bawah sudah baik. Pertahankan kerapian penataan sepatu.")
    else:
        tips.append("Terdeteksi kepadatan visual (clutter) tinggi pada kontur fragmen dan titik kunci ORB.")
        if feats["clutter_ratio_bot_top"] > 1.5 or feats["kp_ratio_bottom"] > 0.55:
            tips.append("Prioritaskan merapikan area bawah (lantai/rak bawah): sejajarkan pasangan sepatu yang tercecer.")
        if feats["num_contours"] > 100:
            tips.append(f"Terdeteksi {feats['num_contours']} kontur terpisah — susun sepatu berpasangan agar tidak menumpuk acak.")
        if feats["edge_density_mid"] > 0.08:
            tips.append("Atur ulang posisi sepatu pada zona tengah rak agar selaras dan tidak saling bertumpukan.")
    return tips


# ------------------------------------------------------------------------------
# 3. Route & Endpoint Flask (Single Port 5000)
# ------------------------------------------------------------------------------
@app.route("/dashboard")
def index():
    samples = list_sample_images(DATA_DIR)
    feature_count = len(getattr(svm_model, "feature_names_in_", [])) or 43
    return render_template(
        "index.html",
        metrics=model_metrics,
        samples=samples,
        feature_count=feature_count,
    )


# Domain tunnel yang boleh dipakai sebagai alamat ESP32 (pisahkan dengan koma).
# Dipakai saat app jalan di server publik dan ESP32 dijangkau lewat link tunnel dari laptop.
ESP32_TUNNEL_HOSTS = tuple(
    h.strip().lower()
    for h in os.environ.get("ESP32_TUNNEL_HOSTS", "trycloudflare.com").split(",")
    if h.strip()
)


def _esp32_base(raw):
    """Validasi alamat ESP32: http ke IP lokal/*.local, ATAU https ke domain tunnel yang diizinkan."""
    raw = (raw or ESP32_DEFAULT_URL).strip().rstrip("/")
    if "://" not in raw:
        raw = "http://" + raw
    parsed = urllib.parse.urlparse(raw)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or not host:
        raise ValueError("Alamat ESP32 tidak valid (contoh: http://192.168.4.1)")

    # Jalur tunnel: wajib https dan domainnya persis/subdomain dari daftar yang diizinkan
    if any(host == h or host.endswith("." + h) for h in ESP32_TUNNEL_HOSTS):
        if parsed.scheme != "https":
            raise ValueError("Link tunnel harus diawali https://")
        return f"https://{parsed.netloc}"

    # Jalur lokal: hanya http ke IP privat atau *.local
    if parsed.scheme != "http":
        raise ValueError("Alamat lokal ESP32 harus diawali http:// (contoh: http://192.168.4.1)")
    ok = host.endswith(".local")
    if not ok:
        try:
            ok = ipaddress.ip_address(host).is_private
        except ValueError:
            ok = False
    if not ok:
        raise ValueError(
            "Alamat ESP32 harus IP lokal (mis. 192.168.4.1), berakhiran .local, "
            "atau link tunnel yang diizinkan (https://xxxx.trycloudflare.com)"
        )
    return f"http://{parsed.netloc}"


def _esp32_disabled_response():
    return jsonify({
        "status": "error",
        "message": "Mode ESP32 hanya aktif saat aplikasi dijalankan lokal di laptop "
                   "yang terhubung ke Wi-Fi ESP32-CAM.",
    }), 403


@app.route("/")
@app.route("/live")
def live_page():
    return render_template(
        "live.html",
        esp32_enabled=ESP32_PROXY,
        esp32_url=ESP32_DEFAULT_URL,
        yolo_available=is_yolo_installed(),
    )


_ESP32_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _esp32_get(url, timeout=8, max_bytes=1024):
    """Panggil endpoint ESP32 secara langsung tanpa proxy sistem dan dengan Connection: close."""
    req = urllib.request.Request(
        url,
        headers={"Connection": "close", "User-Agent": "KlasifikasiCitra/1.0"},
    )
    with _ESP32_OPENER.open(req, timeout=timeout) as resp:
        ctype = resp.headers.get("Content-Type", "")
        data = resp.read(max_bytes)
    return ctype, data


@app.route("/api/esp32/frame", methods=["GET"])
def api_esp32_frame():
    """Ambil 1 foto JPEG terbaru dari ESP32-CAM ({url}/capture) dan teruskan ke browser."""
    if not ESP32_PROXY:
        return _esp32_disabled_response()
    try:
        base = _esp32_base(request.args.get("url"))
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    try:
        # Wi-Fi ESP32 kadang tersendat (lonjakan 2 dtk): beri waktu 20 dtk dan coba ulang 1x
        try:
            ctype, data = _esp32_get(base + "/capture", timeout=20, max_bytes=ESP32_MAX_BYTES + 1)
        except Exception:
            time.sleep(0.5)
            ctype, data = _esp32_get(base + "/capture", timeout=20, max_bytes=ESP32_MAX_BYTES + 1)
    except Exception as exc:
        return jsonify({
            "status": "error",
            "message": f"Tidak bisa mengambil foto dari ESP32 ({base}/capture): {exc}. "
                       "Pastikan laptop terhubung ke Wi-Fi ShoeSense-CAM dan tab capture lain ditutup.",
        }), 502
    if len(data) > ESP32_MAX_BYTES or not ctype.startswith("image/"):
        return jsonify({"status": "error", "message": "Balasan ESP32 bukan gambar JPEG yang valid"}), 502
    resp = Response(data, mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/esp32/led", methods=["GET"])
def api_esp32_led():
    """Nyalakan/matikan LED indikator ESP32 ({url}/led?state=on|off)."""
    if not ESP32_PROXY:
        return _esp32_disabled_response()
    try:
        base = _esp32_base(request.args.get("url"))
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    state = "on" if request.args.get("state") == "on" else "off"
    try:
        _esp32_get(f"{base}/led?state={state}", timeout=4, max_bytes=1024)
    except Exception as exc:
        return jsonify({"status": "error", "message": f"LED ESP32 gagal: {exc}"}), 502
    return jsonify({"status": "success", "led": state})


@app.route("/api/live", methods=["POST"])
def api_live():
    """Endpoint ringan untuk klasifikasi real-time & mode trigger YOLO.

    Parameter opsional (form atau query):
    - yolo_person: '1' untuk mengecek kehadiran orang (COCO class person=0)
    - classify_mode:
        * 'always'   : selalu jalankan SVM (default jika yolo_person=0)
        * 'if_clear' : jalankan SVM hanya jika tidak ada orang (default jika yolo_person=1)
        * 'never'    : hanya cek YOLO tanpa menjalankan SVM (hemat CPU saat standby)
    """
    try:
        frame = request.files.get("image")
        if frame is None:
            return jsonify({"status": "error", "message": "Frame tidak dikirim"}), 400

        buf = np.frombuffer(frame.read(), dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            return jsonify({"status": "error", "message": "Frame tidak valid"}), 400

        yolo_raw = (request.form.get("yolo_person") or request.args.get("yolo_person") or "0").lower()
        use_yolo = yolo_raw in ("1", "true", "yes")
        default_mode = "if_clear" if use_yolo else "always"
        classify_mode = (
            request.form.get("classify_mode")
            or request.args.get("classify_mode")
            or default_mode
        ).lower()
        if classify_mode not in ("always", "if_clear", "never"):
            classify_mode = default_mode

        t_total = time.perf_counter()
        person_info = {"has_person": False, "person_count": 0, "max_conf": 0.0, "boxes": []}
        yolo_ms = 0.0

        if use_yolo:
            t_y = time.perf_counter()
            person_info = detect_person_yolo(bgr)
            yolo_ms = (time.perf_counter() - t_y) * 1000.0

        should_classify = (
            classify_mode == "always"
            or (classify_mode == "if_clear" and not person_info["has_person"])
        )

        payload = {
            "status": "success",
            "has_person": person_info["has_person"],
            "person_count": person_info["person_count"],
            "person_max_conf": person_info["max_conf"],
            "person_boxes": person_info["boxes"],
            "yolo_ms": round(yolo_ms, 1),
            "classified": False,
        }

        if should_classify:
            t_s = time.perf_counter()
            feats, _ = extract_features_from_bgr(bgr, with_visuals=False)
            pred_label, proba_dict = predict_from_features(svm_model, feats)
            svm_ms = (time.perf_counter() - t_s) * 1000.0
            payload.update({
                "classified": True,
                "prediction": pred_label,
                "p_berantakan": round(proba_dict.get("berantakan", 0.0), 4),
                "p_rapi": round(proba_dict.get("rapi", 0.0), 4),
                "svm_ms": round(svm_ms, 1),
            })

        payload["elapsed_ms"] = round((time.perf_counter() - t_total) * 1000.0, 1)
        return jsonify(payload)
    except Exception as exc:
        logger.exception("Gagal memproses frame live")
        return jsonify({"status": "error", "message": f"Gagal memproses frame: {exc}"}), 500


@app.route("/api/status", methods=["GET"])
def api_status():
    samples = list_sample_images(DATA_DIR, limit_per_class=200)
    return jsonify({
        "status": "ok",
        "service": "klasifikasi-citra",
        "model_loaded": svm_model is not None,
        "yolo_installed": is_yolo_installed(),
        "yolo_loaded": _yolo_model is not None,
        "classes": list(getattr(svm_model, "classes_", VALID_CLASSES)),
        "sample_count": len(samples),
    })


@app.route("/api/samples", methods=["GET"])
def api_samples():
    cls_filter = request.args.get("class", "all").lower()
    samples = list_sample_images(DATA_DIR, limit_per_class=20)
    if cls_filter in VALID_CLASSES:
        samples = [s for s in samples if s["class"] == cls_filter]
    return jsonify({"status": "success", "samples": samples})


@app.route("/api/sample-image/<cls_name>/<path:filename>", methods=["GET"])
def api_sample_image(cls_name, filename):
    if cls_name not in VALID_CLASSES:
        return jsonify({"status": "error", "message": "Kelas sampel tidak valid"}), 404
    safe_name = os.path.basename(filename)
    cls_dir = os.path.join(DATA_DIR, cls_name)
    if not os.path.isfile(os.path.join(cls_dir, safe_name)):
        return jsonify({"status": "error", "message": "File sampel tidak ditemukan"}), 404
    return send_from_directory(cls_dir, safe_name)


@app.route("/api/classify", methods=["POST"])
def api_classify():
    try:
        image_stream = None
        source_name = "Foto Laboratorium"

        if "image" in request.files and request.files["image"].filename:
            uploaded = request.files["image"]
            image_stream = uploaded.stream
            source_name = uploaded.filename or "Unggahan Pengguna"
        else:
            payload = request.get_json(silent=True) or {}
            sample_cls = payload.get("sample_class", "")
            sample_file = os.path.basename(payload.get("sample_file", ""))
            if sample_cls in VALID_CLASSES and sample_file:
                sample_path = os.path.join(DATA_DIR, sample_cls, sample_file)
                if not os.path.isfile(sample_path):
                    return jsonify({"status": "error", "message": "File sampel tidak ditemukan"}), 404
                image_stream = sample_path
                source_name = f"[{sample_cls.upper()}] {sample_file}"

        if image_stream is None:
            return jsonify({
                "status": "error",
                "message": "Tidak ada gambar yang dikirim. Unggah file, ambil foto kamera, atau pilih sampel.",
            }), 400

        img_pil = Image.open(image_stream).convert("RGB")
        img_np = np.array(img_pil)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        t0 = time.perf_counter()
        feats, visuals = extract_features_from_bgr(img_bgr)
        pred_label, proba_dict = predict_from_features(svm_model, feats)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        confidence = proba_dict.get(pred_label, max(proba_dict.values()))
        recommendations = build_recommendations(pred_label, feats)

        return jsonify({
            "status": "success",
            "source": source_name,
            "prediction": pred_label,
            "confidence": round(confidence, 4),
            "probabilities": {
                "rapi": round(proba_dict.get("rapi", 0.0), 4),
                "berantakan": round(proba_dict.get("berantakan", 0.0), 4),
            },
            "elapsed_ms": round(elapsed_ms, 2),
            "features": feats,
            "recommendations": recommendations,
            "visuals": {
                "original": array_to_data_url(visuals["rgb"]),
                "zones": array_to_data_url(visuals["zones"]),
                "edges": array_to_data_url(visuals["edges"]),
                "contours": array_to_data_url(visuals["contours"]),
                "orb": array_to_data_url(visuals["orb"]),
            },
        })
    except Exception as exc:
        logger.exception("Gagal memproses klasifikasi citra")
        return jsonify({"status": "error", "message": f"Gagal memproses gambar: {exc}"}), 500


# ------------------------------------------------------------------------------
# 4. Main Server Entrypoint
# ------------------------------------------------------------------------------
def preload_yolo_async():
    """Muat & warmup YOLO di background saat server start agar klik Mulai pertama langsung cepat."""
    if not is_yolo_installed() or not os.path.exists(YOLO_MODEL_PATH):
        return

    def _worker():
        try:
            get_yolo_model()
        except Exception as exc:
            logger.warning("Preload YOLO dilewati: %s", exc)

    threading.Thread(target=_worker, daemon=True).start()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    logger.info("Memulai Klasifikasi Citra Service pada port %s...", port)
    preload_yolo_async()
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)