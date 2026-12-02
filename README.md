# 😷 Détection de Port du Masque en Temps Réel

## Description
Système de détection et de classification automatique du port du masque facial en temps réel par Deep Learning (**Transfer Learning sur MobileNetV2**). L'application détecte les visages via un réseau **OpenCV DNN (Caffe SSD)** et classe chaque visage en **3 catégories** :

- ✅ **Masque OK** (`with_mask`) — Masque correctement porté
- ⚠️ **Masque Mal Porté** (`mask_weared_incorrect`) — Masque mal positionné
- ❌ **Pas de Masque** (`without_mask`) — Aucun masque détecté

## Architecture & Fonctionnalités
```text
Flux Webcam → Détection de visages (OpenCV DNN / Caffe SSD) → Prétraitement RGB (224×224) → Classification CNN (MobileNetV2) → Lissage temporel
```

- **Inférence asynchrone multithread :** Exécution du détecteur de visages et du classifieur dans un thread dédié afin de maintenir un flux vidéo fluide sans blocage d'affichage.
- **Lissage temporel (`PredictionSmoother`) :** Vote pondéré par la confiance sur plusieurs frames consécutives pour éliminer les oscillations de prédiction.
- **Contrôles clavier en direct :**
  - `q` : Quitter l'application et afficher le résumé statistique
  - `s` : Enregistrer une capture d'écran (`capture_<timestamp>.png`)
  - `r` : Réinitialiser les statistiques de détection

## Structure du Projet
```text
mask-detection/
├── face_detector/               # Détecteur de visages OpenCV DNN (Caffe SSD)
│   ├── deploy.prototxt
│   └── res10_300x300_ssd_iter_140000.caffemodel
├── models/                      # Modèle entraîné et courbes de performance
│   ├── mask_detector_final.keras
│   └── *.png                    # Matrices de confusion, courbes ROC et d'apprentissage
├── realtime_detection.py        # Application principale de détection temps réel (webcam)
├── evaluate.py                  # Script d'évaluation sur jeu de test
├── mask_detection_v4.ipynb      # Notebook d'entraînement et d'expérimentation
├── requirements.txt             # Dépendances Python
└── README.md
```

## Installation

1. **Cloner le dépôt :**
   ```bash
   git clone [https://github.com/houcine0078/mask-detection.git](https://github.com/houcine0078/mask-detection.git)
   cd mask-detection
   ```

2. **Créer et activer un environnement virtuel :**
   ```bash
   # Windows (PowerShell)
   python -m venv venv
   .\venv\Scripts\Activate.ps1

   # Linux / macOS
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Installer les dépendances :**
   ```bash
   pip install -r requirements.txt
   pip install "opencv-python>=4.7,<5.0"
   ```

## Utilisation

### Détection en temps réel (Webcam)
```bash
python realtime_detection.py
```

### Évaluation du modèle
*(Nécessite un dossier `data/test/{with_mask,without_mask}`)*
```bash
python evaluate.py
```

### Entraînement / Expérimentation
```bash
jupyter notebook mask_detection_v4.ipynb
```

## Technologies
- **Langage :** Python 3.10+
- **Deep Learning :** TensorFlow / Keras (MobileNetV2, entrée RGB `224×224`)
- **Vision par Ordinateur :** OpenCV (`cv2.dnn` Caffe SSD)
- **Analyse & Visualisation :** NumPy, Matplotlib, Seaborn, Scikit-learn

## Auteur
**Houcine Oumeslakht**  
Cycle d'Ingénieur — Développement Digital et Systèmes d'Information, EMSI Rabat  
GitHub : [@houcine0078](https://github.com/houcine0078)
