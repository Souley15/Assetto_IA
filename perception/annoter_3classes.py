# -*- coding: utf-8 -*-
"""Outil d'annotation rapide 3 classes pour Version_souley.

Classes (simples et ultra-fiables) :
  0 = Fond / Hors-piste (par défaut partout : rien à tracer !)
  1 = Piste praticable  (touche '1', vert)
  2 = Vibreur           (touche '2', rouge)

Commandes souris & clavier :
  - Clic gauche        : ajouter un sommet au polygone en cours
  - Clic droit / Entrée: remplir le polygone avec la classe active
  - '1' / '2' / '0'    : sélectionner Piste / Vibreur / Gomme (Hors-piste)
  - 'u'                : retirer le dernier sommet du polygone en cours
  - 'r'                : réinitialiser le masque de l'image courante
  - 's'                : sauvegarder et passer à l'image suivante
  - 'n' / 'p'          : image suivante / précédente (sans sauvegarder)
  - 'q' ou Échap       : quitter
"""

import json
import sys
from pathlib import Path
import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import config as C

COULEURS_CLASSES_BGR = {
    0: (40, 40, 40),
    1: (70, 210, 80),   # Piste : vert
    2: (40, 60, 240),   # Vibreur : rouge
}


def lire_image_unicode(chemin):
    raw = np.fromfile(str(chemin), dtype=np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def ecrire_png_unicode(chemin, arr):
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise OSError(f"Impossible d'encoder {chemin}")
    buf.tofile(str(chemin))


def annoter_session(dossier_captures):
    """Lance l'annotateur OpenCV 3 classes sur un dossier de captures."""
    C.assurer_dossiers()
    src = Path(dossier_captures)
    if not src.is_dir():
        raise FileNotFoundError(f"Dossier de captures introuvable : {src}")

    images = sorted(src.glob("*.png"))
    if not images:
        raise RuntimeError(f"Aucune image PNG trouvée dans {src}")

    dst = C.ANNOTATIONS_DIR / src.name
    dst.mkdir(parents=True, exist_ok=True)

    win = "Annotation 3 classes [1:Piste 2:Vibreur 0:Gomme | Entree:Remplir | s:Sauver | q:Quitter]"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    idx = 0
    classe_active = 1
    polygone = []
    masque = None
    img = None

    def charger(i):
        nonlocal img, masque, polygone
        polygone = []
        img = lire_image_unicode(images[i])
        chemin_m = dst / images[i].name
        if chemin_m.is_file():
            raw = np.fromfile(str(chemin_m), dtype=np.uint8)
            masque = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
            if masque is None or masque.shape != img.shape[:2]:
                masque = np.zeros(img.shape[:2], dtype=np.uint8)
        else:
            masque = np.zeros(img.shape[:2], dtype=np.uint8)

    def remplir_polygone():
        nonlocal polygone
        if len(polygone) >= 3:
            pts = np.array(polygone, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(masque, [pts], int(classe_active))
        polygone = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            polygone.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            remplir_polygone()

    cv2.setMouseCallback(win, on_mouse)
    charger(idx)

    while True:
        # Superposition semi-transparente du masque
        overlay = img.copy()
        for cid in (1, 2):
            overlay[masque == cid] = COULEURS_CLASSES_BGR[cid]
        vis = cv2.addWeighted(img, 0.58, overlay, 0.42, 0.0)

        # Polygone en cours
        if len(polygone) >= 1:
            c = COULEURS_CLASSES_BGR[classe_active]
            for p in polygone:
                cv2.circle(vis, p, 4, c, -1, cv2.LINE_AA)
            if len(polygone) >= 2:
                cv2.polylines(vis, [np.array(polygone, dtype=np.int32)], False, c, 2, cv2.LINE_AA)

        deja = "OK" if (dst / images[idx].name).is_file() else "A FAIRE"
        nom_cls = C.CLASSES_UNET[classe_active]
        bandeau = (
            f"[{idx+1}/{len(images)}] {images[idx].name} ({deja}) | "
            f"Classe: {classe_active}={nom_cls} | [1/2/0] [Entree/ClicD] [u] [s=Sauver] [q]"
        )
        cv2.putText(vis, bandeau, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, bandeau, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow(win, vis)
        k = cv2.waitKey(25) & 0xFF

        if k == ord("1"):
            classe_active = 1
        elif k == ord("2"):
            classe_active = 2
        elif k == ord("0"):
            classe_active = 0
        elif k in (13, 10):  # Entrée
            remplir_polygone()
        elif k == ord("u") and polygone:
            polygone.pop()
        elif k == ord("r"):
            masque[:] = 0
            polygone = []
        elif k == ord("s"):
            remplir_polygone()
            ecrire_png_unicode(dst / images[idx].name, masque)
            print(f"  Sauvegardé : {dst / images[idx].name}")
            if idx + 1 < len(images):
                idx += 1
                charger(idx)
        elif k == ord("n"):
            if idx + 1 < len(images):
                idx += 1
                charger(idx)
        elif k == ord("p"):
            if idx > 0:
                idx -= 1
                charger(idx)
        elif k in (ord("q"), 27):
            break

    cv2.destroyAllWindows()
    nb_faites = len(list(dst.glob("*.png")))
    meta = {
        "source_captures": str(src),
        "classes": C.CLASSES_UNET,
        "nb_images_total": len(images),
        "nb_masques_annotes": nb_faites,
    }
    (dst / "annotations.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Annotation terminée : {nb_faites}/{len(images)} masques dans {dst}")
    return dst


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage : python perception/annoter_3classes.py <dossier_captures>")
        sys.exit(1)
    annoter_session(sys.argv[1])
