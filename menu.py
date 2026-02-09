"""
Menu interactif pour le système de détection d'armes
"""
import os
import sys

def clear_screen():
    """Efface l'écran"""
    os.system('cls' if os.name == 'nt' else 'clear')

def print_header():
    """Affiche l'en-tête"""
    clear_screen()
    print("="*60)
    print("  🔫 SYSTÈME DE DÉTECTION D'ARMES EN TEMPS RÉEL")
    print("="*60)
    print()

def check_model_exists():
    """Vérifie si un modèle existe"""
    return os.path.exists('models/weapon_model.h5')

def check_dataset_ready():
    """Vérifie si le dataset est prêt"""
    categories = ['pistolet', 'fusil', 'couteau', 'aucune_arme']
    total_images = 0

    for category in categories:
        path = f'dataset/{category}'
        if os.path.exists(path):
            images = len([f for f in os.listdir(path) if f.endswith(('.jpg', '.png', '.jpeg'))])
            total_images += images

    return total_images >= 100  # Au moins 100 images au total

def menu_principal():
    """Menu principal"""
    while True:
        print_header()

        # Statut du système
        model_exists = check_model_exists()
        dataset_ready = check_dataset_ready()

        print("📊 STATUT DU SYSTÈME:")
        print(f"   Modèle entraîné: {'✅ Oui' if model_exists else '❌ Non'}")
        print(f"   Dataset prêt: {'✅ Oui' if dataset_ready else '❌ Non'}")
        print()
        print("-"*60)
        print()

        # Options du menu
        print("QUE VOULEZ-VOUS FAIRE ?")
        print()
        print("📦 PRÉPARATION")
        print("   1. Installer les dépendances")
        print("   2. Tester le système")
        print("   3. Préparer le dataset")
        print("   4. Vérifier le dataset")
        print()
        print("🤖 ENTRAÎNEMENT DU MODÈLE")
        if model_exists:
            print("   5. Entraîner un nouveau modèle (écraser l'ancien)")
            print("   6. Ré-entraîner le modèle existant avec nouvelles images")
            print("   7. Fine-tuning du modèle existant")
        else:
            print("   5. Entraîner un nouveau modèle")
        print()
        print("🎥 DÉTECTION")
        if model_exists:
            print("   8. Lancer la détection en temps réel (webcam)")
            print("   9. Tester le modèle sur des images")
            print("   10. Tester avec snapshot webcam")
        else:
            print("   8-10. [Nécessite un modèle entraîné]")
        print()
        print("   0. Quitter")
        print()
        print("-"*60)

        choice = input("\n👉 Votre choix: ").strip()

        if choice == '0':
            print("\n👋 Au revoir !")
            sys.exit(0)
        elif choice == '1':
            install_dependencies()
        elif choice == '2':
            test_system()
        elif choice == '3':
            prepare_dataset()
        elif choice == '4':
            check_dataset()
        elif choice == '5':
            train_new_model()
        elif choice == '6' and model_exists:
            retrain_model()
        elif choice == '7' and model_exists:
            finetune_model()
        elif choice == '8' and model_exists:
            launch_realtime_detection()
        elif choice == '9' and model_exists:
            test_on_images()
        elif choice == '10' and model_exists:
            test_webcam_snapshot()
        else:
            print("\n❌ Choix invalide !")
            input("\nAppuyez sur Entrée pour continuer...")

def install_dependencies():
    """Installe les dépendances"""
    print_header()
    print("📦 INSTALLATION DES DÉPENDANCES\n")
    print("Installation en cours... Cela peut prendre quelques minutes.\n")
    os.system('pip install -r requirements.txt')
    print("\n✅ Installation terminée !")
    input("\nAppuyez sur Entrée pour continuer...")

def test_system():
    """Test du système"""
    print_header()
    print("🧪 TEST DU SYSTÈME\n")
    os.system('python test_system.py')
    input("\nAppuyez sur Entrée pour continuer...")

def prepare_dataset():
    """Prépare le dataset"""
    print_header()
    print("📁 PRÉPARATION DU DATASET\n")
    os.system('python prepare_dataset.py')
    input("\nAppuyez sur Entrée pour continuer...")

def check_dataset():
    """Vérifie le dataset"""
    print_header()
    print("✓ VÉRIFICATION DU DATASET\n")
    os.system('python prepare_dataset.py --check')
    input("\nAppuyez sur Entrée pour continuer...")

def train_new_model():
    """Entraîne un nouveau modèle"""
    print_header()
    print("🤖 ENTRAÎNEMENT D'UN NOUVEAU MODÈLE\n")

    if check_model_exists():
        print("⚠️  ATTENTION: Un modèle existe déjà !")
        confirm = input("Voulez-vous l'écraser ? (oui/non): ").strip().lower()
        if confirm not in ['oui', 'o', 'yes', 'y']:
            print("\n❌ Opération annulée.")
            input("\nAppuyez sur Entrée pour continuer...")
            return

    print("\n📊 Configuration de l'entraînement:")
    epochs = input("Nombre d'epochs (défaut: 30): ").strip()
    batch_size = input("Taille du batch (défaut: 32): ").strip()

    epochs = epochs if epochs else "30"
    batch_size = batch_size if batch_size else "32"

    cmd = f'python model_training.py --epochs {epochs} --batch_size {batch_size}'
    print(f"\n🚀 Lancement: {cmd}\n")
    os.system(cmd)

    print("\n✅ Entraînement terminé !")
    input("\nAppuyez sur Entrée pour continuer...")

def retrain_model():
    """Ré-entraîne le modèle existant"""
    print_header()
    print("🔄 RÉ-ENTRAÎNEMENT DU MODÈLE EXISTANT\n")
    print("Le modèle existant sera chargé et continué avec vos nouvelles images.\n")

    epochs = input("Nombre d'epochs supplémentaires (défaut: 10): ").strip()
    batch_size = input("Taille du batch (défaut: 32): ").strip()

    epochs = epochs if epochs else "10"
    batch_size = batch_size if batch_size else "32"

    cmd = f'python model_training.py --continue-training --epochs {epochs} --batch_size {batch_size}'
    print(f"\n🚀 Lancement: {cmd}\n")
    os.system(cmd)

    print("\n✅ Ré-entraînement terminé !")
    input("\nAppuyez sur Entrée pour continuer...")

def finetune_model():
    """Fine-tuning du modèle"""
    print_header()
    print("🎯 FINE-TUNING DU MODÈLE\n")
    print("Fine-tuning avec dégel des dernières couches du modèle de base.\n")

    epochs = input("Nombre d'epochs (défaut: 10): ").strip()
    epochs = epochs if epochs else "10"

    cmd = f'python model_training.py --finetune --epochs {epochs}'
    print(f"\n🚀 Lancement: {cmd}\n")
    os.system(cmd)

    print("\n✅ Fine-tuning terminé !")
    input("\nAppuyez sur Entrée pour continuer...")

def launch_realtime_detection():
    """Lance la détection en temps réel"""
    print_header()
    print("🎥 DÉTECTION EN TEMPS RÉEL\n")

    print("Options d'alerte:")
    print("1. Bip sonore + Synthèse vocale (recommandé)")
    print("2. Bip sonore uniquement")
    print("3. Synthèse vocale uniquement")
    print("4. Aucune alerte sonore")

    alert_choice = input("\nChoix (défaut: 1): ").strip()
    alert_choice = alert_choice if alert_choice else "1"

    print("\n📹 Démarrage de la webcam...")
    print("Appuyez sur 'q' dans la fenêtre pour quitter\n")

    if alert_choice == "2":
        # Modifier main.py temporairement pour désactiver la voix
        print("Mode: Bip sonore uniquement")
        os.system('python -c "from main import WeaponDetector; WeaponDetector(enable_voice=False).detect()"')
    elif alert_choice == "3":
        print("Mode: Synthèse vocale uniquement")
        os.system('python -c "from main import WeaponDetector; WeaponDetector(enable_beep=False).detect()"')
    elif alert_choice == "4":
        print("Mode: Aucune alerte sonore")
        os.system('python -c "from main import WeaponDetector; WeaponDetector(enable_beep=False, enable_voice=False).detect()"')
    else:
        print("Mode: Bip + Voix")
        os.system('python main.py')

    input("\nAppuyez sur Entrée pour continuer...")

def test_on_images():
    """Test sur des images"""
    print_header()
    print("🖼️  TEST SUR DES IMAGES\n")

    print("Options:")
    print("1. Tester une image spécifique")
    print("2. Tester un dossier d'images")

    choice = input("\nChoix: ").strip()

    if choice == "1":
        image_path = input("Chemin de l'image: ").strip()
        os.system(f'python visualize_predictions.py --image "{image_path}"')
    elif choice == "2":
        folder_path = input("Chemin du dossier: ").strip()
        samples = input("Nombre d'images à tester (défaut: 5): ").strip()
        samples = samples if samples else "5"
        os.system(f'python visualize_predictions.py --directory "{folder_path}" --samples {samples}')

    input("\nAppuyez sur Entrée pour continuer...")

def test_webcam_snapshot():
    """Test avec snapshot webcam"""
    print_header()
    print("📸 TEST AVEC SNAPSHOT WEBCAM\n")
    print("Prenez une photo avec la webcam et testez la détection.\n")
    print("ESPACE = Prendre photo | Q = Quitter\n")

    os.system('python visualize_predictions.py --webcam')

    input("\nAppuyez sur Entrée pour continuer...")

if __name__ == "__main__":
    try:
        menu_principal()
    except KeyboardInterrupt:
        print("\n\n👋 Au revoir !")
        sys.exit(0)

