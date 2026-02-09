"""
Script pour visualiser et tester les prédictions du modèle sur des images
"""
import cv2
import numpy as np
from tensorflow import keras
import matplotlib.pyplot as plt
from pathlib import Path
import sys

class ModelTester:
    def __init__(self, model_path='models/weapon_model.h5'):
        """
        Initialise le testeur de modèle
        """
        try:
            self.model = keras.models.load_model(model_path)
            print(f"✓ Modèle chargé: {model_path}")
        except Exception as e:
            print(f"✗ Erreur lors du chargement du modèle: {e}")
            sys.exit(1)

        self.classes = ['pistolet', 'fusil', 'couteau', 'aucune_arme']
        self.colors = {
            'pistolet': (255, 0, 0),
            'fusil': (255, 100, 0),
            'couteau': (200, 0, 100),
            'aucune_arme': (0, 255, 0)
        }

    def preprocess_image(self, image_path):
        """
        Prétraite une image pour la prédiction
        """
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Impossible de charger l'image: {image_path}")

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (224, 224))
        img_normalized = img_resized / 255.0
        img_batch = np.expand_dims(img_normalized, axis=0)

        return img_rgb, img_batch

    def predict_image(self, image_path):
        """
        Fait une prédiction sur une image
        """
        img_original, img_preprocessed = self.preprocess_image(image_path)

        predictions = self.model.predict(img_preprocessed, verbose=0)[0]

        # Trier les prédictions
        sorted_indices = np.argsort(predictions)[::-1]

        results = []
        for idx in sorted_indices:
            results.append({
                'class': self.classes[idx],
                'confidence': float(predictions[idx])
            })

        return img_original, results

    def visualize_prediction(self, image_path, save_path=None):
        """
        Visualise la prédiction avec un graphique
        """
        img, results = self.predict_image(image_path)

        # Créer la figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # Afficher l'image
        ax1.imshow(img)
        ax1.axis('off')

        # Ajouter le titre avec la prédiction principale
        top_pred = results[0]
        title_color = 'red' if top_pred['class'] != 'aucune_arme' else 'green'
        ax1.set_title(
            f"Prédiction: {top_pred['class'].upper()}\nConfiance: {top_pred['confidence']:.1%}",
            fontsize=14,
            fontweight='bold',
            color=title_color
        )

        # Graphique des probabilités
        classes = [r['class'] for r in results]
        confidences = [r['confidence'] for r in results]
        colors_list = [self.colors[c] for c in classes]
        colors_list_normalized = [(r/255, g/255, b/255) for b, g, r in colors_list]

        bars = ax2.barh(classes, confidences, color=colors_list_normalized)
        ax2.set_xlabel('Confiance', fontsize=12)
        ax2.set_title('Probabilités par classe', fontsize=14, fontweight='bold')
        ax2.set_xlim(0, 1)

        # Ajouter les valeurs sur les barres
        for i, (bar, conf) in enumerate(zip(bars, confidences)):
            ax2.text(conf + 0.02, i, f'{conf:.1%}', va='center', fontsize=10)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Résultat sauvegardé: {save_path}")

        plt.show()

        return results

    def test_directory(self, directory_path, num_samples=5):
        """
        Teste le modèle sur plusieurs images d'un dossier
        """
        directory = Path(directory_path)

        if not directory.exists():
            print(f"✗ Dossier non trouvé: {directory_path}")
            return

        # Trouver toutes les images
        image_extensions = ['*.jpg', '*.jpeg', '*.png']
        images = []
        for ext in image_extensions:
            images.extend(directory.glob(ext))

        if not images:
            print(f"✗ Aucune image trouvée dans {directory_path}")
            return

        print(f"✓ {len(images)} images trouvées")
        print(f"Test sur {min(num_samples, len(images))} images...\n")

        # Tester un échantillon
        for i, img_path in enumerate(images[:num_samples]):
            print(f"\n{'='*50}")
            print(f"Image {i+1}: {img_path.name}")
            print('='*50)

            try:
                _, results = self.predict_image(img_path)

                for j, result in enumerate(results):
                    prefix = "→" if j == 0 else " "
                    print(f"{prefix} {result['class']:15} : {result['confidence']:.2%}")

            except Exception as e:
                print(f"✗ Erreur: {e}")

    def test_webcam_snapshot(self):
        """
        Prend une photo depuis la webcam et la teste
        """
        print("Ouverture de la webcam...")
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("✗ Impossible d'ouvrir la webcam")
            return

        print("✓ Webcam ouverte")
        print("Appuyez sur ESPACE pour prendre une photo")
        print("Appuyez sur Q pour quitter")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            cv2.putText(frame, "ESPACE = Photo | Q = Quitter", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow('Test Webcam', frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord(' '):
                # Prendre une photo
                snapshot_path = 'test_snapshot.jpg'
                cv2.imwrite(snapshot_path, frame)
                print(f"\n✓ Photo sauvegardée: {snapshot_path}")

                cap.release()
                cv2.destroyAllWindows()

                # Tester la photo
                print("\nAnalyse de la photo...\n")
                self.visualize_prediction(snapshot_path, 'test_snapshot_result.png')

                return

            elif key == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

def main():
    """
    Point d'entrée principal
    """
    import argparse

    parser = argparse.ArgumentParser(description='Tester le modèle de détection d\'armes')
    parser.add_argument('--model', type=str, default='models/weapon_model.h5',
                       help='Chemin vers le modèle')
    parser.add_argument('--image', type=str, help='Tester une image spécifique')
    parser.add_argument('--directory', type=str, help='Tester un dossier d\'images')
    parser.add_argument('--webcam', action='store_true', help='Tester avec la webcam')
    parser.add_argument('--samples', type=int, default=5,
                       help='Nombre d\'images à tester (pour --directory)')

    args = parser.parse_args()

    print("="*50)
    print("TEST DU MODÈLE DE DÉTECTION D'ARMES")
    print("="*50)

    tester = ModelTester(args.model)

    if args.image:
        print(f"\nTest de l'image: {args.image}\n")
        tester.visualize_prediction(args.image)

    elif args.directory:
        print(f"\nTest du dossier: {args.directory}\n")
        tester.test_directory(args.directory, args.samples)

    elif args.webcam:
        print("\nMode webcam\n")
        tester.test_webcam_snapshot()

    else:
        print("\nAucune option spécifiée. Utilisez --help pour voir les options.")
        print("\nExemples:")
        print("  python visualize_predictions.py --image path/to/image.jpg")
        print("  python visualize_predictions.py --directory dataset/pistolet")
        print("  python visualize_predictions.py --webcam")

if __name__ == "__main__":
    main()

