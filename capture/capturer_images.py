# -*- coding: utf-8 -*-
"""Capture d'images RGB variées pour l'entraînement multi-circuits du U-Net 3 classes.

Enregistre automatiquement une image toutes les `intervalle_s` secondes tant que la
voiture roule (> 15 km/h) dans :
  Version_souley/data/captures/<circuit>_<YYYYMMDD_HHMMSS>/
"""

import datetime
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import config as C
from capture.assetto_io import (
    CameraReader,
    close_telemetry,
    extraire_capteurs_embarques,
    management,
    next_packet,
    open_telemetry,
)


def capturer_session(nb_images=40, intervalle_s=1.2, nom_circuit=None):
    """Capture `nb_images` diversifiées en roulant dans Assetto Corsa."""
    C.assurer_dossiers()
    cfg = management("get_config")
    infos = management("get_static_info")
    circuit = nom_circuit or str(infos.get("TrackName", "circuit_inconnu")).replace("/", "_")
    voiture = str(infos.get("CarModel", "?"))

    horodatage = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    dossier = C.CAPTURES_DIR / f"{circuit}_{horodatage}"
    dossier.mkdir(parents=True, exist_ok=True)

    print(f"=== Capture multi-circuits : {circuit} ({voiture}) ===")
    print(f"  Objectif : {nb_images} images (1 toutes les {intervalle_s:.1f} s dès > 15 km/h)")
    print(f"  Dossier  : {dossier}")
    print("  Roule normalement (lignes droites, virages gauche/droite, vibreurs, ombres). Ctrl+C pour arrêter.\n")

    cam = CameraReader(cfg)
    sock = open_telemetry()
    captures = []
    dernier_t = 0.0

    try:
        while len(captures) < nb_images:
            pkt = next_packet(sock, timeout=3.0)
            cap = extraire_capteurs_embarques(pkt)
            if cap["vitesse_kmh"] < 15.0:
                continue
            maintenant = time.monotonic()
            if maintenant - dernier_t < intervalle_s:
                continue

            seq, stamp, img = cam.read(timeout=2.0, require_new=True)
            nom_fichier = f"img_{len(captures):04d}.png"
            ok, buf = cv2.imencode(".png", img)
            if ok:
                buf.tofile(str(dossier / nom_fichier))
            captures.append(
                {
                    "fichier": nom_fichier,
                    "seq": seq,
                    "timestamp": stamp,
                    "vitesse_kmh": round(cap["vitesse_kmh"], 2),
                    "lacet_rads": round(cap["lacet_rads"], 4),
                    "pneus_dehors": cap["pneus_dehors"],
                }
            )
            dernier_t = maintenant
            print(f"  [{len(captures):3d}/{nb_images}] {nom_fichier} | {cap['vitesse_kmh']:5.1f} km/h")
    except KeyboardInterrupt:
        print("\nCapture interrompue par l'utilisateur.")
    finally:
        close_telemetry(sock)

    meta = {
        "circuit": circuit,
        "voiture": voiture,
        "cadrage": C.CADRAGE_NOM,
        "date": horodatage,
        "nb_images": len(captures),
        "images": captures,
    }
    (dossier / "session.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSession terminée : {len(captures)} images enregistrées dans {dossier}")
    return dossier


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    capturer_session(nb_images=n)
