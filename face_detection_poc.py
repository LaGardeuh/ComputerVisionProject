import cv2
import sys
import time
import torch
from facenet_pytorch import MTCNN

def main():
    # Init du device, on force le CUDA si dispo
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device set to: {device}")

    try:
        # Initialisation du modèle MTCNN pour chopper les visages
        # keep_all=True pour avoir plusieurs visages sur la même frame
        mtcnn = MTCNN(keep_all=True, device=device)
    except Exception as e:
        print(f"Erreur init MTCNN: {e}")
        sys.exit(1)

    cap = cv2.VideoCapture(0)

    # TODO: gérer le cas où la cam crash en plein milieu (cap.isOpened() renvoie False d'un coup ?)
    if not cap.isOpened():
        print("Impossible d'ouvrir la webcam.")
        sys.exit(1)
        
    print("Caméra OK. Appuie sur 'q' pour quitter.")

    prev_time = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame drop.")
            break

        # MTCNN a besoin de RGB, cv2 bosse en BGR par défaut
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Détection (boxes = [x1, y1, x2, y2])
        boxes, _ = mtcnn.detect(rgb_frame)

        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = [int(b) for b in box]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, 'Face', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Petit caclul de FPS pour build le benchmark
        current_time = time.time()
        fps = 1 / (current_time - prev_time) if prev_time > 0 else 0
        prev_time = current_time
        
        # FIXME: optimiser le resize de la frame avant detection pour gagner des FPS si ça lag trop
        cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        cv2.imshow('Face Detection - PoC', frame)

        # print(boxes) # Debug coords 

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q') or key == 27: # 'q', 'Q', ou Echap
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
