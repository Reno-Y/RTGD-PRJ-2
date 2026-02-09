"""
Script de test pour vérifier que toutes les dépendances sont installées correctement
"""

def test_imports():
    """
    Teste l'importation de toutes les bibliothèques nécessaires
    """
    print("="*50)
    print("TEST DES DÉPENDANCES")
    print("="*50)

    tests = []

    # Test TensorFlow
    try:
        import tensorflow as tf
        version = tf.__version__
        print(f"✓ TensorFlow {version} installé")
        tests.append(True)
    except ImportError as e:
        print(f"✗ TensorFlow non installé: {e}")
        tests.append(False)

    # Test Keras
    try:
        from tensorflow import keras
        print(f"✓ Keras intégré à TensorFlow")
        tests.append(True)
    except ImportError as e:
        print(f"✗ Keras non disponible: {e}")
        tests.append(False)

    # Test OpenCV
    try:
        import cv2
        version = cv2.__version__
        print(f"✓ OpenCV {version} installé")
        tests.append(True)
    except ImportError as e:
        print(f"✗ OpenCV non installé: {e}")
        tests.append(False)

    # Test NumPy
    try:
        import numpy as np
        version = np.__version__
        print(f"✓ NumPy {version} installé")
        tests.append(True)
    except ImportError as e:
        print(f"✗ NumPy non installé: {e}")
        tests.append(False)

    # Test pyttsx3
    try:
        import pyttsx3
        print(f"✓ pyttsx3 installé")
        tests.append(True)
    except ImportError as e:
        print(f"✗ pyttsx3 non installé: {e}")
        tests.append(False)

    # Test Matplotlib
    try:
        import matplotlib
        version = matplotlib.__version__
        print(f"✓ Matplotlib {version} installé")
        tests.append(True)
    except ImportError as e:
        print(f"✗ Matplotlib non installé: {e}")
        tests.append(False)

    # Test PIL
    try:
        from PIL import Image
        print(f"✓ Pillow (PIL) installé")
        tests.append(True)
    except ImportError as e:
        print(f"✗ Pillow non installé: {e}")
        tests.append(False)

    print("\n" + "="*50)

    if all(tests):
        print("✓ TOUS LES TESTS RÉUSSIS!")
        print("Vous pouvez commencer à utiliser le projet.")
        return True
    else:
        print("✗ CERTAINS TESTS ONT ÉCHOUÉ")
        print("\nPour installer les dépendances manquantes:")
        print("pip install -r requirements.txt")
        return False

def test_webcam():
    """
    Teste si la webcam est accessible
    """
    print("\n" + "="*50)
    print("TEST DE LA WEBCAM")
    print("="*50)

    try:
        import cv2

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("✗ Impossible d'ouvrir la webcam")
            print("\nSolutions possibles:")
            print("1. Vérifiez que votre webcam est connectée")
            print("2. Vérifiez les permissions de la webcam")
            print("3. Essayez un autre index: cv2.VideoCapture(1)")
            return False

        ret, frame = cap.read()
        cap.release()

        if not ret:
            print("✗ Impossible de lire depuis la webcam")
            return False

        print(f"✓ Webcam accessible")
        print(f"✓ Résolution: {frame.shape[1]}x{frame.shape[0]}")
        return True

    except Exception as e:
        print(f"✗ Erreur lors du test de la webcam: {e}")
        return False

def test_audio():
    """
    Teste le système de synthèse vocale
    """
    print("\n" + "="*50)
    print("TEST DE LA SYNTHÈSE VOCALE")
    print("="*50)

    try:
        import pyttsx3

        engine = pyttsx3.init()
        print("✓ Moteur de synthèse vocale initialisé")

        # Test sans parler (pour ne pas déranger)
        voices = engine.getProperty('voices')
        print(f"✓ {len(voices)} voix disponibles")

        response = input("\nTester l'audio? (o/n): ")
        if response.lower() == 'o':
            print("Lecture du message test...")
            engine.say("Système de détection d'armes opérationnel")
            engine.runAndWait()
            print("✓ Test audio terminé")

        return True

    except Exception as e:
        print(f"✗ Erreur avec pyttsx3: {e}")
        print("\nSur Windows, essayez:")
        print("pip install pypiwin32")
        return False

def test_gpu():
    """
    Vérifie si un GPU est disponible pour TensorFlow
    """
    print("\n" + "="*50)
    print("TEST GPU")
    print("="*50)

    try:
        import tensorflow as tf

        gpus = tf.config.list_physical_devices('GPU')

        if gpus:
            print(f"✓ {len(gpus)} GPU(s) détecté(s)")
            for gpu in gpus:
                print(f"  - {gpu.name}")
            print("\n✓ L'entraînement utilisera le GPU (plus rapide)")
        else:
            print("⚠️ Aucun GPU détecté")
            print("L'entraînement utilisera le CPU (plus lent)")
            print("\nPour utiliser un GPU:")
            print("1. Vérifiez que vous avez une carte NVIDIA")
            print("2. Installez tensorflow-gpu et CUDA")

        return True

    except Exception as e:
        print(f"✗ Erreur lors de la détection GPU: {e}")
        return False

def test_model_structure():
    """
    Teste la création d'un modèle simple
    """
    print("\n" + "="*50)
    print("TEST DE CRÉATION DE MODÈLE")
    print("="*50)

    try:
        from tensorflow import keras
        from tensorflow.keras import layers

        print("Création d'un modèle test...")

        model = keras.Sequential([
            layers.Input(shape=(224, 224, 3)),
            layers.Conv2D(32, 3, activation='relu'),
            layers.GlobalAveragePooling2D(),
            layers.Dense(4, activation='softmax')
        ])

        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        print("✓ Modèle créé avec succès")
        print(f"✓ Paramètres: {model.count_params():,}")

        return True

    except Exception as e:
        print(f"✗ Erreur lors de la création du modèle: {e}")
        return False

def test_dataset_structure():
    """
    Vérifie la structure du dataset
    """
    print("\n" + "="*50)
    print("TEST DE LA STRUCTURE DU DATASET")
    print("="*50)

    import os
    from pathlib import Path

    dataset_path = Path('dataset')
    required_folders = ['pistolet', 'fusil', 'couteau', 'aucune_arme']

    if not dataset_path.exists():
        print("✗ Dossier 'dataset' non trouvé")
        print("\nCréez-le avec: python prepare_dataset.py")
        return False

    all_exist = True
    for folder in required_folders:
        folder_path = dataset_path / folder
        if folder_path.exists():
            count = len(list(folder_path.glob('*.jpg'))) + len(list(folder_path.glob('*.png')))
            print(f"✓ {folder:15} : {count} images")
        else:
            print(f"✗ {folder:15} : dossier manquant")
            all_exist = False

    if all_exist:
        print("\n✓ Structure du dataset correcte")
        return True
    else:
        print("\n✗ Structure du dataset incomplète")
        print("Créez-la avec: python prepare_dataset.py")
        return False

def main():
    """
    Lance tous les tests
    """
    print("\n" + "="*60)
    print("  VÉRIFICATION DU SYSTÈME DE DÉTECTION D'ARMES")
    print("="*60)

    results = []

    # Tests obligatoires
    results.append(("Dépendances", test_imports()))
    results.append(("Webcam", test_webcam()))
    results.append(("Audio", test_audio()))

    # Tests optionnels
    results.append(("GPU", test_gpu()))
    results.append(("Modèle", test_model_structure()))
    results.append(("Dataset", test_dataset_structure()))

    # Résumé
    print("\n" + "="*60)
    print("RÉSUMÉ DES TESTS")
    print("="*60)

    for name, result in results:
        status = "✓" if result else "✗"
        print(f"{status} {name}")

    print("\n" + "="*60)

    critical_tests = results[:3]  # Dépendances, Webcam, Audio
    if all(r[1] for r in critical_tests):
        print("✓ SYSTÈME PRÊT!")
        print("\nProchaines étapes:")
        print("1. Préparez votre dataset: python prepare_dataset.py")
        print("2. Entraînez le modèle: python model_training.py")
        print("3. Lancez la détection: python main.py")
    else:
        print("✗ SYSTÈME NON PRÊT")
        print("\nCorrigez les erreurs ci-dessus avant de continuer.")

if __name__ == "__main__":
    main()

