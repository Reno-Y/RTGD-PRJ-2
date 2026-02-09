import cv2
import numpy as np
from tensorflow import keras
import pyttsx3
from datetime import datetime
import os
import winsound  # Pour le bip sonore sur Windows

class WeaponDetector:
    def __init__(self, model_path='models/weapon_model.h5', enable_beep=True, enable_voice=True):
        """
        Initialise le détecteur d'armes

        Args:
            model_path: Chemin vers le modèle
            enable_beep: Activer le bip sonore
            enable_voice: Activer la synthèse vocale
        """
        if os.path.exists(model_path):
            self.model = keras.models.load_model(model_path)
            print(f"Modèle chargé depuis {model_path}")
        else:
            print(f"ATTENTION: Modèle non trouvé à {model_path}")
            print("Veuillez d'abord entraîner le modèle avec model_training.py")
            self.model = None

        # Classes d'armes détectables
        self.weapon_classes = ['pistolet', 'fusil', 'couteau', 'aucune_arme']

        # Options d'alerte
        self.enable_beep = enable_beep
        self.enable_voice = enable_voice

        # Initialisation du moteur de synthèse vocale
        if self.enable_voice:
            try:
                self.engine = pyttsx3.init()
                self.engine.setProperty('rate', 150)  # Vitesse de parole
                self.engine.setProperty('volume', 1.0)  # Volume
            except Exception as e:
                print(f"Attention: Synthèse vocale non disponible - {e}")
                self.enable_voice = False
                self.engine = None
        else:
            self.engine = None

        # Initialisation de la webcam
        self.cap = cv2.VideoCapture(0)

        # Historique des détections pour éviter les alertes répétées
        self.last_alert_time = None
        self.alert_cooldown = 3  # secondes entre chaque alerte

    def preprocess_frame(self, frame):
        """
        Prétraite une image pour la prédiction
        """
        img = cv2.resize(frame, (224, 224))
        img = img / 255.0
        return np.expand_dims(img, axis=0)

    def alert(self, weapon_type, confidence):
        """
        Émet une alerte sonore et visuelle
        """
        current_time = datetime.now()

        # Éviter les alertes répétées trop rapprochées
        if self.last_alert_time:
            time_diff = (current_time - self.last_alert_time).total_seconds()
            if time_diff < self.alert_cooldown:
                return

        message = f"Alerte! {weapon_type} détecté avec {confidence:.0%} de certitude"
        timestamp = current_time.strftime("%H:%M:%S")
        print(f"[{timestamp}] {message}")

        # Bip sonore d'alerte
        if self.enable_beep:
            try:
                # Émet 3 bips rapides d'alerte (fréquence 2500 Hz, durée 200ms)
                for _ in range(3):
                    winsound.Beep(2500, 200)
            except Exception as e:
                print(f"Attention: Impossible d'émettre le bip - {e}")

        # Alerte vocale
        if self.enable_voice and self.engine:
            try:
                self.engine.say(message)
                self.engine.runAndWait()
            except Exception as e:
                print(f"Attention: Synthèse vocale échouée - {e}")

        self.last_alert_time = current_time

    def detect(self):
        """
        Lance la détection en temps réel depuis la webcam
        """
        if self.model is None:
            print("Erreur: Aucun modèle chargé. Arrêt du programme.")
            return

        print("Détection d'armes en cours...")
        print("Appuyez sur 'q' pour quitter")

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Erreur: Impossible de lire la webcam")
                break

            # Prétraitement et prédiction
            processed = self.preprocess_frame(frame)
            predictions = self.model.predict(processed, verbose=0)
            class_idx = np.argmax(predictions[0])
            confidence = predictions[0][class_idx]

            weapon = self.weapon_classes[class_idx]

            # Affichage des informations
            color = (0, 255, 0)  # Vert par défaut
            text = f"{weapon}: {confidence:.2%}"

            # Détection d'arme avec seuil de confiance
            if weapon != 'aucune_arme' and confidence > 0.75:
                self.alert(weapon, confidence)
                color = (0, 0, 255)  # Rouge pour danger
                text = f"DANGER: {weapon} - {confidence:.2%}"

                # Encadrement rouge
                cv2.rectangle(frame, (10, 10), (frame.shape[1]-10, frame.shape[0]-10),
                            (0, 0, 255), 5)

            # Affichage du texte sur l'image
            cv2.putText(frame, text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

            # Affichage de toutes les probabilités
            y_offset = 70
            for i, (cls, prob) in enumerate(zip(self.weapon_classes, predictions[0])):
                text_prob = f"{cls}: {prob:.2%}"
                cv2.putText(frame, text_prob, (10, y_offset + i*30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # Affichage de l'image
            cv2.imshow('Detection Armes - Real Time', frame)

            # Quitter avec 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # Libération des ressources
        self.cap.release()
        cv2.destroyAllWindows()
        print("Détection arrêtée")

def main():
    """
    Point d'entrée principal
    """
    print("="*50)
    print("Système de Détection d'Armes en Temps Réel")
    print("="*50)

    detector = WeaponDetector()
    detector.detect()

if __name__ == "__main__":
    main()

