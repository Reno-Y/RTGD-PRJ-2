"""
Script utilitaire pour télécharger et préparer un dataset d'armes
"""
import os
import requests
from pathlib import Path
import shutil

def create_dataset_structure():
    """
    Crée la structure de dossiers pour le dataset
    """
    dataset_path = Path('dataset')
    categories = ['pistolet', 'fusil', 'couteau', 'aucune_arme']

    print("Création de la structure du dataset...")

    for category in categories:
        category_path = dataset_path / category
        category_path.mkdir(parents=True, exist_ok=True)
        print(f"✓ Créé: {category_path}")

    # Création du fichier README dans le dataset
    readme_content = """# Dataset pour la détection d'armes

## Instructions

Placez vos images dans les dossiers appropriés:

### pistolet/
Images de pistolets, revolvers, armes de poing

### fusil/
Images de fusils, fusils d'assaut, carabines, shotguns

### couteau/
Images de couteaux, lames, armes blanches

### aucune_arme/
Images de scènes diverses sans armes (objets du quotidien, personnes, etc.)

## Recommandations

- **Quantité**: Minimum 500 images par catégorie, idéalement 1000+
- **Qualité**: Résolution minimale 224x224, idéalement 640x480 ou plus
- **Variété**: 
  - Différents angles de vue
  - Différents éclairages
  - Différents backgrounds
  - Différents types d'armes dans chaque catégorie
- **Format**: JPG ou PNG
- **Équilibre**: Même nombre d'images dans chaque catégorie

## Sources suggérées

1. **Roboflow Universe**: https://universe.roboflow.com/
   - Recherchez "weapon detection", "gun detection", "knife detection"
   
2. **Kaggle**: https://www.kaggle.com/datasets
   - Weapon Detection Dataset
   - Gun Detection Dataset
   
3. **Open Images**: https://storage.googleapis.com/openimages/web/index.html
   - Recherchez par classes: handgun, rifle, knife

4. **Images personnelles** (recommandé pour "aucune_arme")
   - Photos d'objets du quotidien
   - Scènes d'intérieur et d'extérieur
   - Personnes sans armes

## Prétraitement

Le script model_training.py s'occupe automatiquement de:
- Redimensionner les images à 224x224
- Normaliser les pixels (0-1)
- Augmentation des données (rotation, zoom, flip, etc.)

## Vérification

Avant l'entraînement, assurez-vous que:
- [ ] Chaque dossier contient au moins 500 images
- [ ] Les images sont au bon format (JPG/PNG)
- [ ] Les images correspondent bien à leur catégorie
- [ ] Pas d'images corrompues
"""

    with open(dataset_path / 'README.md', 'w', encoding='utf-8') as f:
        f.write(readme_content)

    print(f"\n✓ Structure créée avec succès!")
    print(f"\nProcédure suivante:")
    print("1. Téléchargez des images d'armes depuis Roboflow, Kaggle ou Google Images")
    print("2. Placez-les dans les dossiers appropriés")
    print("3. Lancez: python model_training.py")

def create_sample_images():
    """
    Crée des images d'exemple pour tester la structure
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
        import numpy as np

        dataset_path = Path('dataset')
        categories = {
            'pistolet': '🔫 PISTOLET',
            'fusil': '🔫 FUSIL',
            'couteau': '🔪 COUTEAU',
            'aucune_arme': '✓ AUCUNE ARME'
        }

        print("\nCréation d'images d'exemple...")

        for category, text in categories.items():
            for i in range(3):  # 3 images par catégorie
                # Créer une image avec du texte
                img = Image.new('RGB', (224, 224), color=(
                    np.random.randint(100, 200),
                    np.random.randint(100, 200),
                    np.random.randint(100, 200)
                ))
                draw = ImageDraw.Draw(img)

                # Ajouter le texte
                draw.text((10, 100), f"{text}\nSample {i+1}", fill=(255, 255, 255))

                # Sauvegarder
                img_path = dataset_path / category / f'sample_{i+1}.jpg'
                img.save(img_path)

            print(f"✓ Créé 3 images d'exemple dans {category}/")

        print("\n⚠️ ATTENTION: Ces images sont juste des EXEMPLES!")
        print("Remplacez-les par de vraies images d'armes pour l'entraînement.")

    except ImportError:
        print("\n⚠️ Pillow n'est pas installé. Images d'exemple non créées.")
        print("Pour créer des exemples: pip install Pillow")

def check_dataset():
    """
    Vérifie le dataset et affiche des statistiques
    """
    dataset_path = Path('dataset')
    categories = ['pistolet', 'fusil', 'couteau', 'aucune_arme']

    print("\n" + "="*50)
    print("STATISTIQUES DU DATASET")
    print("="*50)

    total = 0
    stats = {}

    for category in categories:
        category_path = dataset_path / category
        if category_path.exists():
            images = list(category_path.glob('*.jpg')) + list(category_path.glob('*.png'))
            count = len(images)
            stats[category] = count
            total += count

            status = "✓" if count >= 500 else "⚠️"
            print(f"{status} {category:15} : {count:5} images")
        else:
            stats[category] = 0
            print(f"✗ {category:15} : dossier manquant")

    print("-"*50)
    print(f"TOTAL              : {total:5} images")

    if total == 0:
        print("\n⚠️ Aucune image trouvée!")
        print("Ajoutez des images dans les dossiers du dataset.")
    elif total < 2000:
        print(f"\n⚠️ Dataset insuffisant ({total} images)")
        print("Recommandation: Au moins 500 images par catégorie (2000 total)")
    else:
        print("\n✓ Dataset suffisant pour l'entraînement!")

    # Vérifier l'équilibre
    if len(set(stats.values())) > 1 and min(stats.values()) > 0:
        ratio = max(stats.values()) / min(stats.values())
        if ratio > 2:
            print(f"\n⚠️ Dataset déséquilibré (ratio: {ratio:.1f}:1)")
            print("Essayez d'avoir un nombre similaire d'images par catégorie.")

def download_sample_dataset():
    """
    Instructions pour télécharger un dataset d'exemple
    """
    print("\n" + "="*50)
    print("TÉLÉCHARGEMENT DE DATASET")
    print("="*50)

    print("\n📥 Sources recommandées pour télécharger des images:\n")

    print("1. ROBOFLOW UNIVERSE (Recommandé)")
    print("   https://universe.roboflow.com/")
    print("   - Cherchez: 'weapon detection' ou 'gun detection'")
    print("   - Téléchargez au format 'Folder Structure'")
    print("   - Réorganisez les images selon nos catégories\n")

    print("2. KAGGLE")
    print("   https://www.kaggle.com/datasets")
    print("   Datasets suggérés:")
    print("   - 'Weapon Detection Dataset'")
    print("   - 'Pistol Detection Dataset'")
    print("   - 'Knife Detection Dataset'\n")

    print("3. GOOGLE IMAGES (Méthode manuelle)")
    print("   Utilisez des outils comme 'Fatkun Batch Download Image'")
    print("   Recherches suggérées:")
    print("   - 'pistol weapon'")
    print("   - 'rifle gun'")
    print("   - 'knife blade'")
    print("   - 'everyday objects' (pour aucune_arme)\n")

    print("⚠️ IMPORTANT:")
    print("- Vérifiez les licences des images")
    print("- Supprimez les images de mauvaise qualité")
    print("- Variez les sources pour un meilleur dataset")

def main():
    """
    Menu principal
    """
    import sys

    print("="*50)
    print("PRÉPARATION DU DATASET")
    print("="*50)

    if len(sys.argv) > 1 and sys.argv[1] == '--check':
        check_dataset()
        return

    # Créer la structure
    create_dataset_structure()

    # Demander si on crée des exemples
    response = input("\nCréer des images d'exemple pour tester? (o/n): ")
    if response.lower() == 'o':
        create_sample_images()

    # Afficher les instructions de téléchargement
    download_sample_dataset()

    print("\n" + "="*50)
    print("Pour vérifier votre dataset, lancez:")
    print("python prepare_dataset.py --check")
    print("="*50)

if __name__ == "__main__":
    main()

