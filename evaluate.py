"""
=============================================================================
 DÉTECTION DE PORT DU MASQUE DE SÉCURITÉ — SCRIPT D'ÉVALUATION
 Métriques : Accuracy, Precision, Recall, F1, Matrice de Confusion, ROC
 Auteur: Mohamed Lemine Ould Cheikh El Moustaphe , Aymen Nadir
 EMSI Rabat — 4IASDR
=============================================================================
"""

import os
import io
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc
)
from PIL import Image
import time

# ===========================================================================
# CONFIGURATION
# ===========================================================================
IMG_SIZE = 299
BATCH_SIZE = 32
CLASSES = ["with_mask", "without_mask"]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_DIR = os.path.join(BASE_DIR, "data", "test")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "mask_detector_best.keras")

if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(MODEL_DIR, "mask_detector_final.keras")


def load_test_data():
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)
    test_gen = test_datagen.flow_from_directory(
        TEST_DIR, target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE, class_mode="categorical", shuffle=False
    )
    print(f"[INFO] Test set: {test_gen.samples} images")
    print(f"[INFO] Classes: {test_gen.class_indices}")
    return test_gen


def _load_images_direct(test_gen):
    """Load images with stdlib open() to avoid tf.io.gfile timeouts on macOS."""
    filepaths = test_gen.filepaths
    total = len(filepaths)
    X = np.empty((total, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    for i, path in enumerate(filepaths):
        if i % 200 == 0:
            print(f"  [{i}/{total}] chargement...", flush=True)
        with open(path, "rb") as f:
            img = Image.open(io.BytesIO(f.read())).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        X[i] = np.array(img, dtype=np.float32) / 255.0
    return X


def get_predictions(model, test_gen):
    print("[INFO] Chargement des images en mémoire...")
    X = _load_images_direct(test_gen)
    print("[INFO] Prédictions en cours...")
    start = time.time()
    y_pred_proba = model.predict(X, batch_size=BATCH_SIZE, verbose=1)
    elapsed = time.time() - start
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = test_gen.classes
    avg_time = (elapsed / len(y_true)) * 1000
    print(f"[INFO] Temps d'inférence moyen: {avg_time:.2f} ms/image")
    print(f"[INFO] FPS estimé: {1000 / avg_time:.1f}")
    return y_true, y_pred, y_pred_proba


def print_classification_report(y_true, y_pred):
    print("\n" + "=" * 60)
    print(" RAPPORT DE CLASSIFICATION")
    print("=" * 60)
    report = classification_report(y_true, y_pred, target_names=CLASSES, digits=4)
    print(report)
    return report


def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=axes[0])
    axes[0].set_title("Matrice de Confusion", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Prédit")
    axes[0].set_ylabel("Réel")

    sns.heatmap(cm_normalized, annot=True, fmt=".2%", cmap="Oranges",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=axes[1])
    axes[1].set_title("Matrice Normalisée", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Prédit")
    axes[1].set_ylabel("Réel")

    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "confusion_matrix.png"), dpi=150)
    plt.show()


def plot_roc_curves(y_true, y_pred_proba):
    # Binaire : une seule courbe (classe positive = without_mask, index 1)
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba[:, 1])
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 7))
    plt.plot(fpr, tpr, color="#e74c3c", linewidth=2,
             label=f"without_mask vs with_mask (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    plt.xlabel("FPR", fontsize=12)
    plt.ylabel("TPR", fontsize=12)
    plt.title("Courbe ROC — Binaire", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "roc_curves.png"), dpi=150)
    plt.show()


def show_sample_predictions(model, test_gen, num_samples=16):
    test_gen.reset()
    batch_paths = test_gen.filepaths[:num_samples]
    images = []
    for path in batch_paths:
        with open(path, "rb") as f:
            img = Image.open(io.BytesIO(f.read())).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        images.append(np.array(img, dtype=np.float32) / 255.0)
    images = np.array(images)
    true_classes = test_gen.classes[:num_samples]
    predictions = model.predict(images, verbose=0)
    pred_classes = np.argmax(predictions, axis=1)

    fig, axes = plt.subplots(4, 4, figsize=(14, 14))
    for i, ax in enumerate(axes.flat):
        if i >= num_samples:
            break
        ax.imshow(images[i])
        pred_cls = CLASSES[pred_classes[i]]
        true_cls = CLASSES[true_classes[i]]
        confidence = predictions[i][pred_classes[i]] * 100
        color = "green" if pred_classes[i] == true_classes[i] else "red"
        ax.set_title(f"Prédit: {pred_cls}\nRéel: {true_cls}\n({confidence:.1f}%)",
                     fontsize=9, color=color, fontweight="bold")
        ax.axis("off")

    plt.suptitle("Exemples de Prédictions", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "sample_predictions.png"), dpi=150)
    plt.show()


def plot_confidence_distribution(y_true, y_pred, y_pred_proba):
    max_confidences = np.max(y_pred_proba, axis=1)
    correct = y_pred == y_true

    plt.figure(figsize=(10, 6))
    plt.hist(max_confidences[correct], bins=30, alpha=0.7, label="Correct", color="#2ecc71")
    plt.hist(max_confidences[~correct], bins=30, alpha=0.7, label="Incorrect", color="#e74c3c")
    plt.xlabel("Confiance", fontsize=12)
    plt.ylabel("Nombre", fontsize=12)
    plt.title("Distribution des Confiances", fontsize=14, fontweight="bold")
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "confidence_distribution.png"), dpi=150)
    plt.show()


def main():
    print("=" * 60)
    print(" DÉTECTION DE MASQUE — ÉVALUATION")
    print("=" * 60)

    if not os.path.exists(MODEL_PATH):
        print(f"[ERREUR] Modèle introuvable: {MODEL_PATH}")
        print("  → Lancez d'abord: python train.py")
        return

    print(f"\n[INFO] Modèle: {MODEL_PATH}")
    model = load_model(MODEL_PATH)

    test_gen = load_test_data()
    y_true, y_pred, y_pred_proba = get_predictions(model, test_gen)

    print_classification_report(y_true, y_pred)
    plot_confusion_matrix(y_true, y_pred)
    plot_roc_curves(y_true, y_pred_proba)
    show_sample_predictions(model, test_gen)
    plot_confidence_distribution(y_true, y_pred, y_pred_proba)

    accuracy = np.mean(y_true == y_pred) * 100
    print(f"\n{'=' * 60}")
    print(f" ACCURACY GLOBALE: {accuracy:.2f}%")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
