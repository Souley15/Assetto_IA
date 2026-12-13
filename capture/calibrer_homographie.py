# -*- coding: utf-8 -*-
"""Calibration unique de l'homographie aller-retour (Vue capot <-> Vue de dessus en mètres).

Permet de convertir :
  - ALLER  : un masque U-Net (pixels) -> grille vue de dessus (mètres) pour extraire
             ecart, angle, largeurs, courbures et distance_visibilite.
  - RETOUR : des points de trajectoire en mètres (avant_m, lateral_m) -> pixels (u, v)
             normalisés [0, 1] pour l'Overlay HUD.

Utilisation interactive :
  1. Mets l'Abarth 500 sur une ligne droite PLATE, bien centrée, en vue capot.
  2. Lance : python capture/calibrer_homographie.py
     (ou passe le chemin d'une capture PNG en argument : python capture/calibrer_homographie.py image.png)
  3. Ajuste les curseurs (hauteur caméra, pitch, FOV, largeur piste de référence)
     jusqu'à ce que les 2 lignes bleues de la grille collent aux bords gauche/droite
     de la route de 5 m jusqu'à 80 m.
  4. Appuie sur 's' pour sauvegarder dans models/homographie_abarth500.json ('q' pour quitter).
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


def calculer_homographie_pinhole(
    largeur_img,
    hauteur_img,
    hauteur_cam_m=1.15,
    pitch_deg=4.0,
    fov_h_deg=56.0,
    decalage_x_px=0.0,
):
    """Calcule l'homographie exacte entre le plan du sol (avant_m, lateral_m) et l'image (u, v).

    Conventions repère sol (voiture) :
      - avant_m   > 0 : devant la voiture (m)
      - lateral_m > 0 : à GAUCHE de la voiture (m), < 0 : à DROITE (m)
    Conventions repère image :
      - u in [0, largeur_img-1] (0 = gauche)
      - v in [0, hauteur_img-1] (0 = haut)
    """
    fov_rad = np.radians(float(fov_h_deg))
    fx = (largeur_img * 0.5) / np.tan(fov_rad * 0.5)
    fy = fx
    cx = largeur_img * 0.5 + float(decalage_x_px)
    cy = hauteur_img * 0.5

    pitch = np.radians(float(pitch_deg))
    cp, sp = np.cos(pitch), np.sin(pitch)

    # 4 points au sol (avant_m, lateral_m) -> projetés dans l'image
    pts_sol = np.array(
        [
            [6.0, 5.0],
            [6.0, -5.0],
            [60.0, 5.0],
            [60.0, -5.0],
        ],
        dtype=np.float32,
    )

    pts_img = []
    for x_avant, y_gauche in pts_sol:
        # Coordonnées dans le repère caméra (Z_cam = avant, X_cam = droite, Y_cam = bas)
        x_cam = -y_gauche
        y_cam_horiz = hauteur_cam_m
        z_cam_horiz = x_avant

        # Rotation de pitch (caméra penchée vers le bas de pitch_deg)
        y_cam = y_cam_horiz * cp - z_cam_horiz * sp
        z_cam = y_cam_horiz * sp + z_cam_horiz * cp
        u = cx + fx * (x_cam / max(z_cam, 1e-4))
        v = cy + fy * (y_cam / max(z_cam, 1e-4))
        pts_img.append([u, v])
    pts_img = np.array(pts_img, dtype=np.float32)

    # H_sol_vers_img : (avant_m, lateral_m) -> (u_px, v_px)
    H_sol_vers_img = cv2.getPerspectiveTransform(pts_sol, pts_img)
    H_img_vers_sol = np.linalg.inv(H_sol_vers_img)

    # Grille BEV en pixels :
    #   colonne c = (BEV_LATERAL_MAX_M - lateral_m) * ppm   (gauche = 0, droite = W_bev)
    #   ligne   r = (BEV_AVANT_MAX_M   - avant_m)   * ppm   (haut = 100 m, bas = BEV_AVANT_MIN_M)
    ppm = C.BEV_PIXELS_PAR_METRE
    w_bev = int(round(2.0 * C.BEV_LATERAL_MAX_M * ppm))
    h_bev = int(round((C.BEV_AVANT_MAX_M - C.BEV_AVANT_MIN_M) * ppm))

    pts_bev = np.array(
        [
            [(C.BEV_LATERAL_MAX_M - y) * ppm, (C.BEV_AVANT_MAX_M - x) * ppm]
            for x, y in pts_sol
        ],
        dtype=np.float32,
    )
    H_img_vers_bev = cv2.getPerspectiveTransform(pts_img, pts_bev)
    H_bev_vers_img = np.linalg.inv(H_img_vers_bev)

    return {
        "largeur_img": int(largeur_img),
        "hauteur_img": int(hauteur_img),
        "hauteur_cam_m": float(hauteur_cam_m),
        "pitch_deg": float(pitch_deg),
        "fov_h_deg": float(fov_h_deg),
        "decalage_x_px": float(decalage_x_px),
        "bev_w": w_bev,
        "bev_h": h_bev,
        "bev_avant_min_m": C.BEV_AVANT_MIN_M,
        "bev_avant_max_m": C.BEV_AVANT_MAX_M,
        "bev_lateral_max_m": C.BEV_LATERAL_MAX_M,
        "bev_ppm": ppm,
        "H_sol_vers_img": H_sol_vers_img.tolist(),
        "H_img_vers_sol": H_img_vers_sol.tolist(),
        "H_img_vers_bev": H_img_vers_bev.tolist(),
        "H_bev_vers_img": H_bev_vers_img.tolist(),
    }


def projeter_sol_vers_norm(points_sol_m, calib):
    """Projette une liste de points (avant_m, lateral_m) en coordonnées normalisées (u, v) in [0, 1]."""
    pts = np.asarray(points_sol_m, dtype=np.float32).reshape(-1, 1, 2)
    H = np.asarray(calib["H_sol_vers_img"], dtype=np.float64)
    img_pts = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    u = img_pts[:, 0] / max(calib["largeur_img"] - 1, 1)
    v = img_pts[:, 1] / max(calib["hauteur_img"] - 1, 1)
    return np.stack([u, v], axis=1)


def dessiner_grille_calibration(image, calib, largeur_piste_m=11.0):
    """Superpose la grille métrique (5 à 80 m) sur l'image pour vérifier visuellement l'alignement."""
    vis = image.copy()
    h, w = vis.shape[:2]
    demi = largeur_piste_m * 0.5

    # Bords gauche / droite et axe central
    distances = np.linspace(5.0, 90.0, 35)
    for lat, couleur, ep in ((demi, (255, 160, 0), 2), (-demi, (255, 160, 0), 2), (0.0, (0, 255, 120), 2)):
        pts = np.column_stack([distances, np.full_like(distances, lat)])
        uv = projeter_sol_vers_norm(pts, calib)
        px = np.rint(uv * [w - 1, h - 1]).astype(np.int32)
        cv2.polylines(vis, [px], False, couleur, ep, cv2.LINE_AA)

    # Graduations transversales
    for d in (5, 10, 20, 40, 60, 80):
        uv = projeter_sol_vers_norm([[d, demi], [d, -demi]], calib)
        p1 = tuple(np.rint(uv[0] * [w - 1, h - 1]).astype(int))
        p2 = tuple(np.rint(uv[1] * [w - 1, h - 1]).astype(int))
        cv2.line(vis, p1, p2, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, f"{d}m", (p2[0] + 6, p2[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)

    return vis


def sauvegarder_homographie(calib, chemin=C.HOMOGRAPHIE_PATH):
    C.assurer_dossiers()
    Path(chemin).write_text(json.dumps(calib, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Homographie sauvegardée dans :", chemin)


def charger_homographie(chemin=C.HOMOGRAPHIE_PATH):
    return json.loads(Path(chemin).read_text(encoding="utf-8"))


def lancer_calibration_interactive(image_path=None):
    """Lance l'interface OpenCV avec curseurs pour calibrer l'homographie en 2 minutes."""
    if image_path is not None:
        raw = np.fromfile(str(image_path), dtype=np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Impossible de lire l'image : {image_path}")
    else:
        from capture.assetto_io import CameraReader, management

        cfg = management("get_config")
        cam = CameraReader(cfg)
        _, _, image = cam.read(timeout=3.0, require_new=False)
        C.assurer_dossiers()
        ok, buf = cv2.imencode(".png", image)
        if ok:
            buf.tofile(str(C.MESURES_DIR / "capture_calibration_homographie.png"))

    h, w = image.shape[:2]
    win = "Calibration Homographie (s=sauvegarder, q=quitter)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, min(1100, w * 2), min(700, h * 2))

    cv2.createTrackbar("Hauteur_cm (50-200)", win, 115, 200, lambda _: None)
    cv2.createTrackbar("Pitch_x10 (-50..150)", win, 90, 200, lambda _: None)  # offset +50 => 4.0 deg
    cv2.createTrackbar("FOV_deg (30-100)", win, 56, 100, lambda _: None)
    cv2.createTrackbar("DecalX (+50)", win, 50, 100, lambda _: None)
    cv2.createTrackbar("LargeurPiste_dm", win, 110, 200, lambda _: None)

    while True:
        h_cam = max(50, cv2.getTrackbarPos("Hauteur_cm (50-200)", win)) / 100.0
        pitch = (cv2.getTrackbarPos("Pitch_x10 (-50..150)", win) - 50) / 10.0
        fov = max(30, cv2.getTrackbarPos("FOV_deg (30-100)", win))
        dx = cv2.getTrackbarPos("DecalX (+50)", win) - 50
        larg = max(60, cv2.getTrackbarPos("LargeurPiste_dm", win)) / 10.0

        calib = calculer_homographie_pinhole(w, h, h_cam, pitch, fov, dx)
        vis = dessiner_grille_calibration(image, calib, largeur_piste_m=larg)
        bev = cv2.warpPerspective(
            image,
            np.asarray(calib["H_img_vers_bev"], dtype=np.float64),
            (calib["bev_w"], calib["bev_h"]),
        )
        bev_aff = cv2.resize(bev, (int(bev.shape[1] * h / bev.shape[0]), h))
        combo = np.hstack([vis, bev_aff])

        cv2.putText(
            combo,
            f"h={h_cam:.2f}m pitch={pitch:.1f}deg FOV={fov}deg | [s] Sauvegarder [q] Quitter",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(win, combo)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("s"):
            sauvegarder_homographie(calib)
            break
        if k in (ord("q"), 27):
            print("Calibration annulée.")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    lancer_calibration_interactive(arg)
