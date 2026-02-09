# Système de Détection d'Armes en Temps Réel

## Description du Projet

Système de détection d'armes utilisant la vision par ordinateur et le machine learning pour identifier en temps réel les armes (pistolets, fusils, couteaux) via une webcam, avec alertes sonores pour aider les forces de l'ordre.

## Fonctionnalités

✅ **Détection en temps réel** via webcam
✅ **Alertes sonores** automatiques lors de la détection d'une arme
✅ **Classification multi-classes**: pistolet, fusil, couteau, aucune arme
✅ **Interface visuelle** avec affichage des probabilités
✅ **Model basé sur MobileNetV2** (transfer learning)

## Structure du Projet

```
RealTimeGunDetection/
├── main.py                  # Détection en temps réel
├── model_training.py        # Entraînement du modèle
├── requirements.txt         # Dépendances Python
├── README.md               # Documentation
├── dataset/                # Images pour l'entraînement
│   ├── pistolet/
│   ├── fusil/
│   ├── couteau/
│   └── aucune_arme/
└── models/                 # Modèles entraînés
    └── weapon_model.h5
```

## Installation

### 1. Cloner le projet

```bash
cd RealTimeGunDetection
```

### 2. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 3. Préparer le dataset

Créez la structure de dossiers suivante et ajoutez vos images:

```
dataset/
├── pistolet/       # Images de pistolets
├── fusil/          # Images de fusils
├── couteau/        # Images de couteaux
└── aucune_arme/    # Images sans armes
```

**Recommandations**:
- Minimum 500 images par catégorie
- Images variées (angles, éclairages, backgrounds différents)
- Résolution minimale: 224x224 pixels
- Formats supportés: JPG, PNG

### Sources de données suggérées:
- [Roboflow Universe](https://universe.roboflow.com/)
- [Kaggle Datasets](https://www.kaggle.com/datasets)
- Google Images (avec précaution pour les droits)
- Images prises manuellement

## Utilisation

### Étape 1: Entraîner le modèle

```bash
python model_training.py --dataset dataset --epochs 30 --batch_size 32
```

Options:
- `--dataset`: Chemin vers le dossier contenant les images
- `--epochs`: Nombre d'epochs d'entraînement (défaut: 30)
- `--batch_size`: Taille des batchs (défaut: 32)
- `--finetune`: Effectuer un fine-tuning d'un modèle existant

### Étape 2: Lancer la détection en temps réel

```bash
python main.py
```

**Contrôles**:
- Appuyez sur `q` pour quitter l'application

## Architecture du Modèle

Le système utilise **MobileNetV2** pré-entraîné sur ImageNet avec transfer learning:

```
Input (224x224x3)
    ↓
MobileNetV2 (frozen)
    ↓
GlobalAveragePooling2D
    ↓
Dense(256, relu) + Dropout(0.5)
    ↓
Dense(128, relu) + Dropout(0.3)
    ↓
Dense(4, softmax)
```

## Performances Attendues

Avec un dataset de qualité:
- **Accuracy**: 85-95%
- **Temps de détection**: ~30-60 FPS (selon hardware)
- **Seuil de confiance**: 75% pour déclencher une alerte

## Configuration des Alertes

Dans `main.py`, vous pouvez ajuster:

```python
self.alert_cooldown = 3  # Secondes entre alertes (ligne 33)
confidence > 0.75        # Seuil de confiance (ligne 100)
```

## Problèmes Courants

### La webcam ne fonctionne pas
```python
# Essayez de changer l'index de la caméra dans main.py ligne 29:
self.cap = cv2.VideoCapture(1)  # ou 2, 3, etc.
```

### Erreur pyttsx3 sur Windows
```bash
pip install pypiwin32
```

### Modèle non trouvé
Assurez-vous d'avoir d'abord entraîné le modèle avec `model_training.py`

### Manque de mémoire GPU
Réduisez le `batch_size`:
```bash
python model_training.py --batch_size 16
```

## Améliorations Futures

- [ ] Détection multi-objets (YOLO/Faster R-CNN)
- [ ] Support des vidéos enregistrées
- [ ] Base de données des détections
- [ ] Interface web
- [ ] Notifications push/email
- [ ] Détection de comportements suspects

## Technologies Utilisées

- **TensorFlow/Keras**: Deep learning
- **OpenCV**: Traitement d'images et webcam
- **MobileNetV2**: Architecture CNN optimisée
- **pyttsx3**: Synthèse vocale
- **NumPy**: Calculs numériques

## Avertissements

⚠️ **Ce projet est à usage éducatif uniquement**

- Vérifiez les lois locales concernant la surveillance
- Respectez la vie privée des personnes
- Ne pas utiliser pour des activités illégales
- Les faux positifs/négatifs sont possibles

## Licence

Ce projet est fourni à des fins éducatives dans le cadre d'un projet d'ingénierie.

## Support

Pour toute question ou problème:
1. Vérifiez les problèmes courants ci-dessus
2. Consultez la documentation TensorFlow/OpenCV
3. Ouvrez une issue avec les détails du problème

## Contributeurs

Projet développé dans le cadre d'un projet d'ingénierie pour la sécurité publique.

---

**Dernière mise à jour**: Février 2026

