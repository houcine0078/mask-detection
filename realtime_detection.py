"""
=============================================================================
 DÉTECTION DE MASQUE — TEMPS RÉEL v2 (PRÉCIS)
 - DNN Face Detector (au lieu de Haar Cascade = plus précis)
 - Lissage temporel (évite les faux positifs qui flashent)
 - Optimisé Mac M4
 Auteur: Mohamed Lemine Ould Cheikh El Moustaphe
 EMSI Rabat — 4IASDR
=============================================================================
"""

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import threading
import time
import os
import urllib.request

# ===========================================================================
# 1. CONFIGURATION
# ===========================================================================
MODEL_PATH = "models/mask_detector_final.keras"
DNN_PROTO = "face_detector/deploy.prototxt"
DNN_MODEL = "face_detector/res10_300x300_ssd_iter_140000.caffemodel"
DNN_PROTO_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
DNN_MODEL_URL = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"

CONFIDENCE_FACE = 0.6       # Seuil détection visage (DNN)
CONFIDENCE_MASK = 0.55      # Seuil classification masque
SMOOTHING_FRAMES = 5        # Nombre de frames pour lisser les prédictions

class_names = ["mask_weared_incorrect", "with_mask", "without_mask"]

COLORS = {
    "with_mask": (0, 220, 0),
    "without_mask": (0, 0, 255),
    "mask_weared_incorrect": (0, 165, 255),
}

LABELS = {
    "with_mask": "MASQUE OK",
    "without_mask": "PAS DE MASQUE",
    "mask_weared_incorrect": "MASQUE MAL PORTE",
}

EMOJI = {
    "with_mask": "[OK]",
    "without_mask": "[X]",
    "mask_weared_incorrect": "[!]",
}


# ===========================================================================
# 2. TÉLÉCHARGER LE MODÈLE DNN FACE DETECTOR
# ===========================================================================
def download_dnn_model():
    """Télécharge le modèle DNN pour la détection de visages (plus précis que Haar)."""
    if not os.path.exists(DNN_PROTO):
        print("[INFO] Telechargement deploy.prototxt...")
        urllib.request.urlretrieve(DNN_PROTO_URL, DNN_PROTO)
    if not os.path.exists(DNN_MODEL):
        print("[INFO] Telechargement res10_300x300 (10MB)...")
        urllib.request.urlretrieve(DNN_MODEL_URL, DNN_MODEL)
    print("[OK] DNN Face Detector pret")


# ===========================================================================
# 3. LISSAGE TEMPOREL — évite les prédictions qui flashent
# ===========================================================================
class PredictionSmoother:
    """
    Lisse les prédictions sur N frames pour éviter les oscillations.
    Pour chaque visage détecté (par position approximative), 
    on garde un historique et on vote par majorité.
    """
    def __init__(self, n_frames=5):
        self.n_frames = n_frames
        self.history = {}  # clé = position approx, valeur = liste de (classe, conf)

    def _pos_key(self, x, y, w, h):
        """Crée une clé approximative basée sur la position du visage."""
        return (round(x / 50) * 50, round(y / 50) * 50)

    def update(self, detections):
        """
        detections: liste de (x, y, w, h, class_name, confidence)
        Retourne les détections lissées.
        """
        current_keys = set()
        results = []

        for (x, y, w, h, cls, conf) in detections:
            key = self._pos_key(x, y, w, h)
            current_keys.add(key)

            if key not in self.history:
                self.history[key] = []
            self.history[key].append((cls, conf))

            # Garder seulement les N dernières
            if len(self.history[key]) > self.n_frames:
                self.history[key] = self.history[key][-self.n_frames:]

            # Vote par majorité pondéré par la confiance
            votes = {}
            for c, co in self.history[key]:
                votes[c] = votes.get(c, 0) + co
            best_cls = max(votes, key=votes.get)
            avg_conf = votes[best_cls] / sum(1 for c, _ in self.history[key] if c == best_cls)

            results.append((x, y, w, h, best_cls, avg_conf))

        # Nettoyer les visages disparus
        old_keys = set(self.history.keys()) - current_keys
        for key in old_keys:
            del self.history[key]

        return results


# ===========================================================================
# 4. WEBCAM THREADÉE
# ===========================================================================
class WebcamStream:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ret, self.frame = self.cap.read()
        self.stopped = False
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret, self.frame = ret, frame

    def read(self):
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else (False, None)

    def stop(self):
        self.stopped = True
        self.thread.join()
        self.cap.release()


# ===========================================================================
# 5. MAIN
# ===========================================================================
def main():
    print("=" * 60)
    print(" DETECTION DE MASQUE — TEMPS REEL v2")
    print(" DNN Face Detector + InceptionV3")
    print(" MobileNetV2 + OpenCV DNN")
    print("=" * 60)

    # --- Télécharger DNN Face Detector ---
    download_dnn_model()

    # --- Charger les modèles ---
    print("\n[INFO] Chargement du modele de classification...")
    model = load_model(MODEL_PATH)

    n_out = model.output_shape[-1]
    assert n_out == len(class_names), \
        f"Le modele a {n_out} sorties mais class_names en a {len(class_names)}"

    # Warm up
    dummy = np.zeros((1, 224, 224, 3), dtype="float32")
    for _ in range(3):
        model(dummy, training=False)

    # Compiler en tf.function
    @tf.function(input_signature=[tf.TensorSpec(shape=[1, 224, 224, 3], dtype=tf.float32)])
    def predict_fast(image):
        return model(image, training=False)

    predict_fast(tf.constant(dummy))
    print("[OK] Modele de classification pret")

    # --- Charger DNN Face Detector ---
    print("[INFO] Chargement DNN Face Detector...")
    face_net = cv2.dnn.readNetFromCaffe(DNN_PROTO, DNN_MODEL)
    print("[OK] DNN Face Detector pret")

    # --- Initialiser ---
    smoother = PredictionSmoother(n_frames=SMOOTHING_FRAMES)
    stream = WebcamStream(0)
    time.sleep(1.0)

    state_lock = threading.Lock()
    shared_state = {
        "results": [],
        "stats": {c: 0 for c in class_names},
        "running": True,
    }

    def detection_worker():
        while shared_state["running"]:
            ret_w, frame_w = stream.read()
            if not ret_w or frame_w is None:
                time.sleep(0.01)
                continue

            h_f, w_f = frame_w.shape[:2]
            blob = cv2.dnn.blobFromImage(frame_w, 1.0, (300, 300), (104.0, 177.0, 123.0))
            face_net.setInput(blob)
            detections = face_net.forward()

            raw_results = []
            for i in range(detections.shape[2]):
                confidence = detections[0, 0, i, 2]
                if confidence < CONFIDENCE_FACE:
                    continue

                box = detections[0, 0, i, 3:7] * np.array([w_f, h_f, w_f, h_f])
                (x1, y1, x2, y2) = box.astype("int")

                w_face = x2 - x1
                h_face = y2 - y1
                margin_x = int(0.1 * w_face)
                margin_y = int(0.1 * h_face)
                x1 = max(0, x1 - margin_x)
                y1 = max(0, y1 - margin_y)
                x2 = min(w_f, x2 + margin_x)
                y2 = min(h_f, y2 + margin_y)

                if x2 <= x1 or y2 <= y1:
                    continue

                face = frame_w[y1:y2, x1:x2]
                if face.size == 0:
                    continue

                face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                face_resized = cv2.resize(face_rgb, (224, 224)).astype("float32") / 255.0
                face_tensor = tf.constant(np.expand_dims(face_resized, 0))

                pred = predict_fast(face_tensor)[0].numpy()
                idx = np.argmax(pred)
                conf = pred[idx]

                if conf > CONFIDENCE_MASK:
                    raw_results.append((x1, y1, x2 - x1, y2 - y1, class_names[idx], conf))

            smoothed = smoother.update(raw_results)
            with state_lock:
                shared_state["results"] = smoothed
                for (_, _, _, _, cls, _) in smoothed:
                    shared_state["stats"][cls] += 1

            time.sleep(0.03)

    worker_thread = threading.Thread(target=detection_worker, daemon=True)
    worker_thread.start()

    frame_count = 0
    fps_list = []

    print("\n[INFO] Webcam 720p lancee")
    print("[INFO] 'q' = quitter | 's' = screenshot | 'r' = reset stats")
    print()

    while True:
        t_start = time.time()

        ret, frame = stream.read()
        if not ret or frame is None:
            continue

        frame_count += 1
        h_frame, w_frame = frame.shape[:2]

        with state_lock:
            last_results = list(shared_state["results"])

        for (x, y, w, h, cls, conf) in last_results:
            color = COLORS[cls]
            label = f"{LABELS[cls]}: {conf*100:.0f}%"

            thickness = 3 if cls == "without_mask" else 2
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)

            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(frame, (x, y - th - 12), (x + tw + 8, y), color, -1)
            cv2.putText(frame, label, (x + 4, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        fps = 1.0 / (time.time() - t_start + 1e-6)
        fps_list.append(fps)
        if len(fps_list) > 30:
            fps_list.pop(0)
        avg_fps = np.mean(fps_list)

        cv2.putText(frame, f"FPS: {avg_fps:.0f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"Visages: {len(last_results)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        y_legend = h_frame - 90
        for cls_name in class_names:
            color = COLORS[cls_name]
            cv2.circle(frame, (20, y_legend), 8, color, -1)
            cv2.putText(frame, LABELS[cls_name], (35, y_legend + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_legend += 25

        cv2.imshow("Mask Detection", frame)

        key = cv2.waitKey(15) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            filename = f"capture_{int(time.time())}.png"
            cv2.imwrite(filename, frame)
            print(f"[INFO] Screenshot: {filename}")
        elif key == ord("r"):
            with state_lock:
                shared_state["stats"] = {c: 0 for c in class_names}
            print("[INFO] Stats reset")

    shared_state["running"] = False
    worker_thread.join(timeout=1.0)
    with state_lock:
        stats = dict(shared_state["stats"])

    # --- Fin ---
    stream.stop()
    cv2.destroyAllWindows()

    print(f"\n{'=' * 40}")
    print(f" FPS moyen: {np.mean(fps_list):.1f}")
    print(f" Total frames: {frame_count}")
    print(f" Stats détections:")
    total = sum(stats.values())
    if total > 0:
        for cls, count in stats.items():
            pct = count / total * 100
            print(f"   {LABELS[cls]}: {count} ({pct:.1f}%)")
    print(f"{'=' * 40}")


if __name__ == "__main__":
    main()