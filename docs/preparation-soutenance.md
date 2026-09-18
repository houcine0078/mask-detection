# 🎓 Préparation Soutenance — Détection de Masque (PFA)

> Fiche de révision complète : points clés du projet + questions/réponses conceptuelles
> du jury. Chiffres réels issus du notebook `mask_detection_v4.ipynb`.
>
> **Auteurs :** Mohamed Lemine Ould Cheikh El Moustaphe · Aymen Nadir — EMSI Rabat, 4IASDR

---

## 📑 Sommaire
1. [Le projet en bref](#1-le-projet-en-bref)
2. [Le pipeline (2 étages)](#2-le-pipeline-2-étages)
3. [Le modèle & Transfer Learning](#3-le-modèle--transfer-learning)
4. [Chiffres à connaître par cœur](#4-chiffres-à-connaître-par-cœur)
5. [Q/R — Accuracy vs Macro F1](#5-qr--accuracy-vs-macro-f1)
6. [Q/R — Softmax vs Sigmoid](#6-qr--softmax-vs-sigmoid)
7. [Q/R — Fusion de datasets ≠ Data Augmentation](#7-qr--fusion-de-datasets--data-augmentation)
8. [Q/R — C'est quoi la Data Augmentation](#8-qr--cest-quoi-la-data-augmentation)
9. [Q/R — Les mécanismes anti-overfitting](#9-qr--les-mécanismes-anti-overfitting-régularisation)
10. [Autres questions pièges probables](#10-autres-questions-pièges-probables)

---

## 1. Le projet en bref
Système de **détection automatique du port du masque de sécurité** : à partir d'une image ou
d'un flux webcam, on détecte les visages puis on les classe en **2 catégories — `with_mask` /
`without_mask`** (classification **binaire** par Deep Learning / Transfer Learning).

---

## 2. Le pipeline (2 étages)
```
Image / Vidéo
   → Détection de visage   (DNN OpenCV — Caffe SSD ResNet 300×300)
   → Classification CNN     (InceptionV3 — 299×299×3)
   → Résultat               (with_mask | without_mask)
```
**Bien insister : deux étages DISTINCTS.**
- **Détection** = *où* sont les visages → modèle OpenCV DNN **pré-entraîné** (non réentraîné par nous).
- **Classification** = *que porte* le visage → **NOTRE** modèle entraîné (InceptionV3).

---

## 3. Le modèle & Transfer Learning

**Base :** InceptionV3 pré-entraîné sur **ImageNet**, `include_top=False`, entrée **299×299×3**,
≈ 22,38 M paramètres.

**Tête personnalisée :**
```
GlobalAveragePooling2D → BatchNorm → Dense(256,relu) → Dropout(0.5)
→ BatchNorm → Dense(128,relu) → Dropout(0.4) → Dense(64,relu) → Dropout(0.3)
→ Dense(2, softmax)
```

**Entraînement en 2 phases :**
| Phase | Base InceptionV3 | Learning rate | Époques | But |
|---|---|---|---|---|
| 1 — Feature extraction | **gelée** | 1e-3 | **5** | Entraîner seulement la tête |
| 2 — Fine-tuning | **40 dernières couches dégelées** | 1e-5 | **8** | Affiner sur visages+masques |

- Optimiseur **Adam**, perte **categorical_crossentropy**.
- Callbacks : EarlyStopping (patience 3), ReduceLROnPlateau, ModelCheckpoint.
- LR très bas en Phase 2 → ne pas détruire les poids ImageNet.

---

## 4. Chiffres à connaître par cœur

| Élément | Valeur |
|---|---|
| **Accuracy test** | **98,39 %** |
| **Macro F1** | **98,39 %** |
| F1 with_mask / without_mask | 98,42 % / 98,36 % |
| Dataset total | **≈ 20 268 images** (3 datasets Kaggle fusionnés) |
| Train / Val / Test | **14 922** / 2 672 / 2 674 |
| Temps d'inférence | ≈ 3,6 ms/image |
| Entrée modèle | 299 × 299 × 3 |

---

## 5. Q/R — Accuracy vs Macro F1

**Q : Quelle différence entre Accuracy globale et Macro F1 ? (les deux = 98,39 %)**

- **Accuracy** = % de bonnes prédictions sur **toutes** les images, sans distinction de classe.
  `Accuracy = (VP + VN) / total`. → **Trompeuse si les classes sont déséquilibrées.**
- **Macro F1** = on calcule le **F1 de chaque classe** séparément, puis **moyenne simple**.
  `F1 = 2 × (Precision × Recall) / (Precision + Recall)`.
  « Macro » = chaque classe compte **autant** → **pas dupe par une classe majoritaire**.

| | Accuracy | Macro F1 |
|---|---|---|
| Mesure | % bonnes réponses au total | équilibre Precision/Recall par classe, moyenné |
| Sensible au déséquilibre ? | **Oui** | **Non** |
| Idéale quand… | classes équilibrées | classes déséquilibrées |

➡️ **Pourquoi égaux ici ?** Parce que le dataset est **équilibré ~50/50** et les 2 classes ont des
perfs quasi identiques. Si déséquilibré, les deux chiffres divergeraient.

> 💬 *« Je rapporte les deux car l'accuracy seule peut tromper sur des classes déséquilibrées ;
> le macro-F1 confirme que le modèle est aussi bon sur les deux classes. Ici ils sont égaux car
> mon dataset est équilibré. »*

---

## 6. Q/R — Softmax vs Sigmoid

**Q : On a utilisé une classification binaire avec sigmoid ?**
→ **NON.** Le modèle utilise **`Dense(2, activation='softmax')` + `categorical_crossentropy`**.

C'est binaire, mais traité comme un cas particulier de **multi-classes (catégoriel)**.

| | **Notre choix (softmax)** | Approche sigmoid |
|---|---|---|
| Neurones de sortie | **2** | 1 |
| Activation | **softmax** | sigmoid |
| Perte | **categorical_crossentropy** | binary_crossentropy |
| Labels | one-hot `[1,0]`/`[0,1]` | scalaire `0`/`1` |

Les deux sont **mathématiquement équivalents** pour 2 classes.

> 💬 *« J'ai utilisé softmax à 2 sorties. C'est équivalent à sigmoid pour 2 classes, mais plus
> extensible : pour passer à 3 classes (ajouter `mask_weared_incorrect`), il suffit de changer
> NUM_CLASSES. »*

⚠️ **Ne jamais dire « j'ai utilisé sigmoid »** → faux par rapport au code (`Dense(2, softmax)`).

---

## 7. Q/R — Fusion de datasets ≠ Data Augmentation

**Q : On a fusionné les datasets pour la data augmentation ?**
→ **Confusion à éviter : ce sont 2 techniques DIFFÉRENTES.**

| | **Fusion de 3 datasets** | **Data Augmentation** |
|---|---|---|
| C'est quoi | Réunir 3 sources d'images **réelles** | Créer des **variantes artificielles** d'images |
| On ajoute… | de **vraies nouvelles** images | des versions **transformées** des mêmes |
| Quand | avant l'entraînement | pendant l'entraînement (à la volée) |

✅ **L'idée exprimée est juste** : fusionner pour que le modèle apprenne les **vrais patterns du
masque** et non les **artefacts d'un seul dataset** (fond, type de masque, éclairage, angle).
On évite le **dataset bias / shortcut learning** → meilleure **généralisation** sur la webcam réelle.

> 💬 *« J'ai fusionné 3 datasets Kaggle pour maximiser la diversité et éviter que le modèle
> apprenne des biais propres à un seul dataset (shortcut learning). Cela améliore la
> généralisation. La data augmentation est une technique complémentaire mais différente. »*

---

## 8. Q/R — C'est quoi la Data Augmentation

**Définition :** technique qui **crée artificiellement de nouvelles images d'entraînement** en
appliquant des **transformations** aux images existantes, pour agrandir et diversifier le dataset
**sans collecter de nouvelles photos**.

**Pourquoi :**
1. Plus de données sans collecte.
2. **Réduit l'overfitting** (le modèle ne mémorise plus par cœur).
3. **Robustesse / généralisation** (angles, luminosité, position variables = conditions webcam).

**Dans le projet (train uniquement) :**
| Transformation | Valeur | Simule |
|---|---|---|
| Rotation | ±25° | tête penchée |
| Zoom | ±25 % | distance |
| Flip horizontal | Oui | côté inversé |
| Décalage H/V | ±20 % | visage non centré |
| Luminosité | [0.7, 1.3] | éclairage |
| Channel shift | 20 | variation couleur |

⚠️ **Jamais sur val/test** (juste `rescale 1/255`) → sinon évaluation faussée.
C'est une forme de **régularisation** (comme le Dropout).

---

## 9. Q/R — Les mécanismes anti-overfitting (régularisation)

**Q : Il y a plusieurs mécanismes en plus de la data augmentation ?**
→ **Oui.** On les appelle la **régularisation**. Le projet en combine **7** :

| # | Mécanisme | Rôle | Dans le projet |
|---|---|---|---|
| 1 | **Data Augmentation** | variantes transformées | rotation, zoom, flip… |
| 2 | **Dropout** | éteint des neurones aléatoirement | 0.5 → 0.4 → 0.3 |
| 3 | **Batch Normalization** | normalise les activations | 2× dans la tête |
| 4 | **Early Stopping** | stoppe avant de surapprendre | patience=3 |
| 5 | **Transfer Learning** | part de poids ImageNet déjà bons | InceptionV3 |
| 6 | **Class Weighting** | équilibre l'influence des classes | 0.7658 / 1.4404 |
| 7 | **Fusion de datasets** | diversité → moins de biais | 3 datasets |

**Autres mécanismes connus (non utilisés ici, mais à connaître) :**
Régularisation **L1/L2** (weight decay), **ReduceLROnPlateau** *(utilisé aussi)*,
**Pooling** *(GlobalAveragePooling utilisé)*, réduire la taille du modèle, **cross-validation**.

**C'est quoi l'overfitting ?**
> Le modèle **mémorise** les données d'entraînement (bruit inclus) au lieu d'apprendre les vrais
> patterns. Symptôme : accuracy train très haute mais accuracy test basse (grand écart).
> La régularisation = toutes les techniques qui réduisent cet écart.

> 💬 *« Pour lutter contre l'overfitting, j'ai combiné plusieurs mécanismes : data augmentation,
> Dropout, BatchNorm, Early Stopping et Transfer Learning. C'est cette combinaison qui donne
> 98,4 % en test sans surapprentissage. »*

---

## 10. Autres questions pièges probables

- **« Pourquoi InceptionV3 ? »** → bon compromis précision/profondeur, modules Inception
  (convolutions multi-échelles), entrée 299 native. *(v3 utilisait MobileNetV2, v4 = InceptionV3.)*
- **« CNN c'est quoi ? »** → convolutions (features locales : bords, textures) + pooling
  (réduction) + couches denses (classification).
- **« Pourquoi geler puis dégeler ? »** → éviter de casser les poids ImageNet quand la tête est
  encore aléatoire (Phase 1), puis affiner (Phase 2) avec un LR très faible.
- **« DNN vs Haar Cascade ? »** → le DNN (SSD ResNet) est plus robuste aux variations de pose,
  d'éclairage et d'occlusion que le Haar Cascade classique.
- **« Lissage temporel ? »** → vote majoritaire pondéré sur 5 frames → évite les prédictions qui
  clignotent en temps réel.
- **« Limites du projet ? »** → 2 classes seulement (pas le masque mal porté, retiré du dataset),
  sensible à l'éclairage/angle extrêmes.
- **« Améliorations futures ? »** → ajouter la classe `mask_weared_incorrect` (3 classes),
  déployer (Flask/edge), modèle plus léger pour mobile, dataset encore plus varié.

---

### ✅ Derniers conseils
- **Teste la démo webcam ce soir** (`python realtime_detection.py`) — vérifie que le modèle se charge.
- Connais le **flux complet** (détection → classification) : question quasi-garantie.
- Retiens **3 chiffres** : **98,39 % accuracy**, **~20 000 images**, **2 phases d'entraînement**.

*Bonne chance ! — EMSI Rabat, 4IASDR — 2025/2026*
