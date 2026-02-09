"""
Configuration du projet
"""

# Paramètres du modèle
MODEL_CONFIG = {
    'input_shape': (224, 224, 3),
    'num_classes': 4,
    'classes': ['pistolet', 'fusil', 'couteau', 'aucune_arme'],
    'confidence_threshold': 0.75,
    'base_model': 'MobileNetV2'
}

# Paramètres d'entraînement
TRAINING_CONFIG = {
    'batch_size': 32,
    'epochs': 30,
    'learning_rate': 0.001,
    'validation_split': 0.2,
    'early_stopping_patience': 5,
    'reduce_lr_patience': 3
}

# Paramètres de détection
DETECTION_CONFIG = {
    'camera_index': 0,
    'alert_cooldown': 3,  # secondes
    'display_width': 640,
    'display_height': 480,
    'fps_target': 30
}

# Paramètres audio
AUDIO_CONFIG = {
    'speech_rate': 150,
    'volume': 1.0,
    'language': 'fr'
}

# Chemins
PATHS = {
    'dataset': 'dataset',
    'models': 'models',
    'model_file': 'models/weapon_model.h5',
    'logs': 'logs'
}

# Augmentation des données
AUGMENTATION_CONFIG = {
    'rotation_range': 20,
    'width_shift_range': 0.2,
    'height_shift_range': 0.2,
    'shear_range': 0.2,
    'zoom_range': 0.2,
    'horizontal_flip': True,
    'fill_mode': 'nearest'
}

