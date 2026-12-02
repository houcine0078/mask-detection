# 🔬 Détection de Port du Masque de Sécurité — PFA

## Description
Projet de Fin d'Année (PFA) — Système de détection automatique du port du masque de sécurité par Transfer Learning sur InceptionV3. Le modèle classifie les visages en 2 catégories :
- ✅ **With Mask** — Masque correctement porté
- ❌ **Without Mask** — Pas de masque

## Architecture
```
Image/Vidéo → Détection de visages (DNN OpenCV / Caffe SSD) → Classification CNN (InceptionV3 299×299) → Résultat
```

## Structure du Projet
```
mask-detection/
├── data/                        # Dataset (train / val / test, 2 classes)
│   ├── train/
│   │   ├── with_mask/
│   │   └── without_mask/
│   ├── val/
│   │   ├── with_mask/
│   │   └── without_mask/
│   └── test/
│       ├── with_mask/
│       └── without_mask/
├── models/                      # Modèles entraînés + courbes / matrices
│   ├── mask_detector_best.keras
│   ├── mask_detector_final.keras
│   └── *.png                    # Courbes, matrices de confusion, ROC
├── face_detector/               # Détecteur de visages OpenCV DNN (Caffe SSD)
│   ├── deploy.prototxt
│   └── res10_300x300_ssd_iter_140000.caffemodel
├── docs/                        # Rapports et présentations
│   ├── Rapport-Détection de Port du Masque de Sécurité.pdf
│   ├── Presentation-Deep.pdf
│   ├── Presentation-PFA.pdf
│   └── livrables.txt
├── mask_detection_v4.ipynb      # Notebook complet (entraînement + évaluation)
├── evaluate.py                  # Script d'évaluation sur le test set
├── realtime_detection.py        # Détection temps réel (webcam)
├── requirements.txt
└── README.md
```

## Installation
```bash
pip install -r requirements.txt
```

## Dataset
Les splits `data_v4/{train,val,test}/{with_mask,without_mask}` proviennent de la fusion de 3 datasets publics Kaggle (face-mask-detection, face-mask-12k, face-mask-detector), filtrés en binaire et équilibrés 50/50.

## Utilisation

### 1. Entraînement
Ouvrir et exécuter le notebook :
```bash
jupyter notebook mask_detection_v4.ipynb
```

### 2. Évaluation
```bash
python evaluate.py
```

### 3. Détection temps réel
```bash
python realtime_detection.py
```

## Technologies
- Python 3.10+
- TensorFlow / Keras 2.16
- OpenCV (DNN face detector)
- InceptionV3 (Transfer Learning, 299×299)
- Matplotlib / Seaborn / scikit-learn

## Auteurs
Mohamed Lemine Ould Cheikh El Moustaphe · Aymen Nadir — EMSI Rabat, 4IASDR
