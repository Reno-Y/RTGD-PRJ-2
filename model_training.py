import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import os
import matplotlib.pyplot as plt

def create_model(num_classes=4):
    """
    Crée le modèle de détection d'armes basé sur MobileNetV2
    """
    print("Création du modèle...")

    # Utilisation de MobileNetV2 pré-entraîné sur ImageNet
    base_model = keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )

    # Geler les couches de base pour le transfer learning
    base_model.trainable = False

    # Construction du modèle complet
    model = keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])

    # Compilation du modèle
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy', 'precision', 'recall']
    )

    print("Modèle créé avec succès!")
    model.summary()

    return model

def prepare_data(dataset_path='dataset', batch_size=32, img_size=(224, 224)):
    """
    Prépare les données d'entraînement et de validation
    """
    print(f"Chargement des données depuis {dataset_path}...")

    # Augmentation des données pour l'entraînement
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    # Seulement rescaling pour la validation
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )

    # Générateur d'entraînement
    train_data = train_datagen.flow_from_directory(
        dataset_path,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )

    # Générateur de validation
    val_data = val_datagen.flow_from_directory(
        dataset_path,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )

    print(f"Classes détectées: {train_data.class_indices}")
    print(f"Nombre d'images d'entraînement: {train_data.samples}")
    print(f"Nombre d'images de validation: {val_data.samples}")

    return train_data, val_data

def plot_training_history(history, save_path='training_history.png'):
    """
    Affiche et sauvegarde l'historique d'entraînement
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Accuracy
    axes[0, 0].plot(history.history['accuracy'], label='Train')
    axes[0, 0].plot(history.history['val_accuracy'], label='Validation')
    axes[0, 0].set_title('Précision du modèle')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # Loss
    axes[0, 1].plot(history.history['loss'], label='Train')
    axes[0, 1].plot(history.history['val_loss'], label='Validation')
    axes[0, 1].set_title('Perte du modèle')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # Precision
    if 'precision' in history.history:
        axes[1, 0].plot(history.history['precision'], label='Train')
        axes[1, 0].plot(history.history['val_precision'], label='Validation')
        axes[1, 0].set_title('Précision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True)

    # Recall
    if 'recall' in history.history:
        axes[1, 1].plot(history.history['recall'], label='Train')
        axes[1, 1].plot(history.history['val_recall'], label='Validation')
        axes[1, 1].set_title('Rappel')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Graphiques sauvegardés dans {save_path}")
    plt.show()

def train_model(dataset_path='dataset', epochs=30, batch_size=32, load_existing=False, existing_model_path='models/weapon_model.h5'):
    """
    Entraîne le modèle de détection d'armes

    Args:
        dataset_path: Chemin vers le dataset
        epochs: Nombre d'epochs
        batch_size: Taille du batch
        load_existing: Si True, charge et continue l'entraînement d'un modèle existant
        existing_model_path: Chemin du modèle existant à charger
    """
    print("="*50)
    print("Entraînement du modèle de détection d'armes")
    print("="*50)

    # Vérification du dossier dataset
    if not os.path.exists(dataset_path):
        print(f"ERREUR: Le dossier {dataset_path} n'existe pas!")
        print("Veuillez créer le dossier avec la structure suivante:")
        print(f"{dataset_path}/")
        print("  ├── pistolet/")
        print("  ├── fusil/")
        print("  ├── couteau/")
        print("  └── aucune_arme/")
        return None

    # Création du dossier models s'il n'existe pas
    os.makedirs('models', exist_ok=True)

    # Préparation des données
    train_data, val_data = prepare_data(dataset_path, batch_size)

    # Création ou chargement du modèle
    if load_existing and os.path.exists(existing_model_path):
        print(f"\n🔄 Chargement du modèle existant: {existing_model_path}")
        try:
            model = keras.models.load_model(existing_model_path)
            print("✓ Modèle chargé avec succès!")
            print("Le modèle sera entraîné avec de nouvelles données...")
        except Exception as e:
            print(f"✗ Erreur lors du chargement: {e}")
            print("Création d'un nouveau modèle...")
            model = create_model(num_classes=len(train_data.class_indices))
    else:
        if load_existing:
            print(f"⚠️ Modèle non trouvé à {existing_model_path}")
            print("Création d'un nouveau modèle...")
        model = create_model(num_classes=len(train_data.class_indices))

    # Callbacks
    callbacks = [
        # Sauvegarde du meilleur modèle
        ModelCheckpoint(
            'models/weapon_model_best.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        # Arrêt précoce si pas d'amélioration
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        # Réduction du learning rate
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]

    # Entraînement
    print("\nDébut de l'entraînement...")
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    # Sauvegarde du modèle final
    model.save('models/weapon_model.h5')
    print("\nModèle sauvegardé dans models/weapon_model.h5")

    # Affichage des résultats
    plot_training_history(history)

    # Évaluation finale
    print("\nÉvaluation finale sur les données de validation:")
    results = model.evaluate(val_data, verbose=0)
    print(f"Loss: {results[0]:.4f}")
    print(f"Accuracy: {results[1]:.4f}")
    if len(results) > 2:
        print(f"Precision: {results[2]:.4f}")
        print(f"Recall: {results[3]:.4f}")

    return model

def fine_tune_model(model_path='models/weapon_model.h5', dataset_path='dataset', epochs=10):
    """
    Fine-tuning du modèle en dégelant certaines couches
    """
    print("="*50)
    print("Fine-tuning du modèle")
    print("="*50)

    # Chargement du modèle
    model = keras.models.load_model(model_path)

    # Dégeler les dernières couches de la base
    base_model = model.layers[0]
    base_model.trainable = True

    # Geler toutes les couches sauf les 20 dernières
    for layer in base_model.layers[:-20]:
        layer.trainable = False

    # Recompilation avec un learning rate plus faible
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy', 'precision', 'recall']
    )

    # Préparation des données
    train_data, val_data = prepare_data(dataset_path)

    # Callbacks
    callbacks = [
        ModelCheckpoint(
            'models/weapon_model_finetuned.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=3,
            restore_best_weights=True,
            verbose=1
        )
    ]

    # Fine-tuning
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    model.save('models/weapon_model_finetuned.h5')
    print("\nModèle fine-tuné sauvegardé dans models/weapon_model_finetuned.h5")

    plot_training_history(history, 'finetuning_history.png')

    return model

def main():
    """
    Point d'entrée principal
    """
    import argparse

    parser = argparse.ArgumentParser(description='Entraînement du modèle de détection d\'armes')
    parser.add_argument('--dataset', type=str, default='dataset', help='Chemin vers le dataset')
    parser.add_argument('--epochs', type=int, default=30, help='Nombre d\'epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Taille du batch')
    parser.add_argument('--finetune', action='store_true', help='Fine-tuning d\'un modèle existant')
    parser.add_argument('--continue-training', action='store_true', help='Continuer l\'entraînement d\'un modèle existant')
    parser.add_argument('--model-path', type=str, default='models/weapon_model.h5', help='Chemin du modèle existant')

    args = parser.parse_args()

    if args.finetune:
        fine_tune_model(
            model_path=args.model_path,
            dataset_path=args.dataset,
            epochs=args.epochs
        )
    else:
        train_model(
            dataset_path=args.dataset,
            epochs=args.epochs,
            batch_size=args.batch_size,
            load_existing=args.continue_training,
            existing_model_path=args.model_path
        )

if __name__ == "__main__":
    main()

