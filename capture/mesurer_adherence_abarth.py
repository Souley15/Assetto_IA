# -*- coding: utf-8 -*-
"""Mesure de l'adhérence réelle de l'Abarth 500 dans Assetto Corsa (zéro CSV requis).

À lancer pendant que tu conduis 4 à 5 tours en attaquant (freinages forts,
virages rapides ET virages lents, accélérations franches).
Le script ne touche à aucune commande : il écoute seulement la télémétrie UDP.

Résultat sauvegardé automatiquement dans :
  Version_souley/data/mesures/physique_abarth500.json
"""

import datetime
import json
import sys
import time
from pathlib import Path
import numpy as np

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import config as C
from capture.assetto_io import (
    close_telemetry,
    extraire_capteurs_embarques,
    management,
    next_packet,
    open_telemetry,
)


def mesurer_adherence_abarth():
    C.assurer_dossiers()
    print("=== Mesure d'adhérence réelle — Abarth 500 ===")
    infos = management("get_static_info")
    voiture = str(infos.get("CarModel", "?"))
    circuit = str(infos.get("TrackName", "?"))
    print(f"  Jeu connecté : voiture={voiture} | circuit={circuit}")
    print("  Roule 4-5 tours en attaquant (freinages tardifs, virages lents & rapides).")
    print("  Appuie sur Ctrl+C quand tu as terminé.\n")

    sock = open_telemetry()
    vitesses_kmh = []
    acc_lat = []
    acc_long_pos = []
    acc_long_neg = []

    v_prec = None
    t_prec = None
    dernier_affichage = time.monotonic()

    try:
        while True:
            pkt = next_packet(sock, timeout=3.0)
            cap = extraire_capteurs_embarques(pkt)
            v_ms = cap["vitesse_ms"]
            v_kmh = cap["vitesse_kmh"]
            t = cap["timestamp"]

            # On ignore l'arrêt et les sorties de piste franches (>2 pneus dehors)
            if v_kmh > 15.0 and cap["pneus_dehors"] <= 2:
                # Accélération latérale = |v * lacet| (en m/s²)
                a_lat = abs(v_ms * cap["lacet_rads"])
                if a_lat < 40.0:
                    vitesses_kmh.append(v_kmh)
                    acc_lat.append(a_lat)

                if v_prec is not None and t_prec is not None:
                    dt = t - t_prec
                    if 0.005 < dt < 0.25:
                        a_long = (v_ms - v_prec) / dt
                        if 0.2 < a_long < 25.0:
                            acc_long_pos.append(a_long)
                        elif -30.0 < a_long < -0.5:
                            acc_long_neg.append(-a_long)

            v_prec, t_prec = v_ms, t

            if time.monotonic() - dernier_affichage >= 2.0 and len(acc_lat) >= 20:
                p99_lat = float(np.percentile(acc_lat, 99))
                p99_acc = float(np.percentile(acc_long_pos, 99)) if len(acc_long_pos) >= 10 else 0.0
                p99_frein = float(np.percentile(acc_long_neg, 99)) if len(acc_long_neg) >= 10 else 0.0
                v_max = float(np.max(vitesses_kmh))
                print(
                    f"  {len(acc_lat):6d} pts | Vmax {v_max:5.1f} km/h | "
                    f"lat {p99_lat:5.2f} m/s² | acc {p99_acc:4.2f} m/s² | frein {p99_frein:5.2f} m/s²"
                )
                dernier_affichage = time.monotonic()
    except KeyboardInterrupt:
        print("\nArrêt demandé — calcul du bilan...")
    finally:
        close_telemetry(sock)

    if len(acc_lat) < 100:
        print("Trop peu de points enregistrés (< 100). Aucun fichier écrasé.")
        return None

    v_arr = np.asarray(vitesses_kmh, dtype=float)
    lat_arr = np.asarray(acc_lat, dtype=float)

    tranches = {}
    for vmin, vmax in ((0, 80), (80, 130), (130, 220)):
        m = (v_arr >= vmin) & (v_arr < vmax)
        if int(m.sum()) >= 30:
            tranches[f"{vmin}-{vmax} km/h"] = {
                "adherence_laterale": float(np.percentile(lat_arr[m], 99)),
                "points": int(m.sum()),
            }

    bilan = {
        "ADHERENCE_LATERALE": float(np.percentile(lat_arr, 99)),
        "ACCELERATION_MAX": float(np.percentile(acc_long_pos, 99)) if len(acc_long_pos) >= 20 else C.PHYSIQUE_DEFAUT["ACCELERATION_MAX"],
        "FREINAGE_MAX": float(np.percentile(acc_long_neg, 99)) if len(acc_long_neg) >= 20 else C.PHYSIQUE_DEFAUT["FREINAGE_MAX"],
        "VITESSE_MAX_KMH": float(min(200.0, max(160.0, np.max(v_arr) * 1.03))),
        "adherence_par_vitesse": tranches,
        "vitesse_max_observee_kmh": float(np.max(v_arr)),
        "points_utilises": int(len(lat_arr)),
        "voiture": voiture,
        "circuit_mesure": circuit,
        "date": datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
    }

    C.PHYSIQUE_ABARTH_PATH.write_text(json.dumps(bilan, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Bilan sauvegardé dans", C.PHYSIQUE_ABARTH_PATH, "===")
    print(f"  ADHERENCE_LATERALE : {bilan['ADHERENCE_LATERALE']:.2f} m/s²")
    print(f"  ACCELERATION_MAX   : {bilan['ACCELERATION_MAX']:.2f} m/s²")
    print(f"  FREINAGE_MAX       : {bilan['FREINAGE_MAX']:.2f} m/s²")
    print(f"  VITESSE_MAX_KMH    : {bilan['VITESSE_MAX_KMH']:.1f} km/h (observé : {bilan['vitesse_max_observee_kmh']:.1f} km/h)")
    for nom, d in tranches.items():
        print(f"    tranche {nom:12s} : {d['adherence_laterale']:.2f} m/s² ({d['points']} pts)")
    return bilan


if __name__ == "__main__":
    mesurer_adherence_abarth()
