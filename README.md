# Face Detection PoC

Un petit script de détection de visages en temps réel avec la webcam, fait dans le cadre de notre projet pour préparer le terrain sur les attaques adversarielles. 

L'idée de base : on voulait d'abord partir sur du Haar Cascade (classique), mais on est vite passé sur un CNN (MTCNN) en PyTorch. Pourquoi ? Parce que pour faire des attaques FGSM plus tard, on a besoin d'un modèle différentiable pour pouvoir calculer le gradient par rapport à l'image d'entrée et générer le bruit adversériel (ou les patchs d'attaque). Et en plus, ça tourne super bien en temps réel grâce à l'accélération GPU.

## Installation

Le plus simple c'est de se faire un petit venv pour pas polluer le système.

```bash
# Créer et activer l'environnement
python -m venv venv
venv\Scripts\activate   # (Sous Windows)
# source venv/bin/activate (Sous Linux/Mac)

# Installer les dépendances
pip install -r requirements.txt
```

## Comment lancer le script ?

Assurez-vous d'avoir une webcam branchée, puis lancez juste le script à la racine du dossier :

```bash
python face_detection_poc.py
```

Ça va ouvrir une fenêtre OpenCV avec le retour caméra en direct, les bounding boxes bien affichées sur les visages détectés et un petit compteur de FPS en haut à gauche pour vérifier la fluidité. 
Pour quitter proprement, appuyez juste sur la touche `q` ou `Echap` quand vous êtes sur la fenêtre vidéo.
