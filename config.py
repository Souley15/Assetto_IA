# -*- coding: utf-8 -*-
"""Configuration centralisée du projet Version_souley.

Architecture 100 % capteurs embarqués (zéro GPS, zéro carte CSV) :
  Caméra capot RGB + Vitesse compteur + Lacet/Volant
    -> U-Net ResNet18 (3 classes : hors-piste, piste, vibreur)
    -> Homographie BEV (vue de dessus en mètres + distance_visibilite)
    -> Cerveau Géométrique PPO (simulateur léger calibré Abarth 500)
    -> Double mode : Overlay HUD coloré (gaz/maintien/frein) ou Pilote Auto vJoy
"""

import json
from pathlib import Path

# =====================================================================
#  1. CHEMINS DU PROJET
# =====================================================================
RACINE = Path(__file__).resolve().parent
PROJET_INFO_DIR = RACINE.parent

DATA_DIR = RACINE / "data"
CAPTURES_DIR = DATA_DIR / "captures"
ANNOTATIONS_DIR = DATA_DIR / "annotations"
MESURES_DIR = DATA_DIR / "mesures"

MODELS_DIR = RACINE / "models"
UNET_DIR = MODELS_DIR / "unet_3classes"
PPO_DIR = MODELS_DIR / "ppo_geometrique"
HOMOGRAPHIE_PATH = MODELS_DIR / "homographie_abarth500.json"
PHYSIQUE_ABARTH_PATH = MESURES_DIR / "physique_abarth500.json"

REPORTS_DIR = RACINE / "reports"

# Plugin Assetto Corsa en lecture seule (aucune modification dans IA_projet_Ouarti)
PLUGIN_SENSORS_DIR = (
    PROJET_INFO_DIR
    / "IA_projet_Ouarti"
    / "assetto_corsa_gym"
    / "assetto_corsa_gym"
    / "AssettoCorsaPlugin"
    / "plugins"
    / "sensors_par"
)

# =====================================================================
#  2. CONNEXION ASSETTO CORSA & CAPTEURS
# =====================================================================
HOST = "127.0.0.1"
PORT_UDP = 2345
PORT_TCP = 2347
VOITURE_CIBLE = "abarth500"
CADRAGE_NOM = "capot_abarth500_v1"
CAMERA_AGE_MAX_S = 0.55
VJOY_DEVICE_ID = 1
VJOY_WATCHDOG_S = 0.7

# =====================================================================
#  3. PERCEPTION U-NET (3 CLASSES, BASE SAINE MULTI-CIRCUITS)
# =====================================================================
CLASSES_UNET = {
    0: "hors_piste",
    1: "piste",
    2: "vibreur",
}
NB_CLASSES_UNET = 3

# Résolution d'entrée U-Net (16:9 exact, multiple de 32 pour ResNet18)
UNET_LARGEUR = 320
UNET_HAUTEUR = 192
UNET_ENCODEUR = "resnet18"

# Circuits recommandés pour entraîner la généralisation visuelle
CIRCUITS_TRAIN_UNET = ["imola", "ks_laguna_seca", "ks_barcelona", "monza"]
CIRCUITS_TEST_UNET = ["magione", "ks_vallelunga", "ks_brands_hatch", "mugello"]

# =====================================================================
#  4. VUE DE DESSUS EN MÈTRES (BEV / HOMOGRAPHIE)
# =====================================================================
# Zone couverte en vue de dessus devant le capot (en mètres)
BEV_AVANT_MIN_M = 3.0       # début juste devant le capot
BEV_AVANT_MAX_M = 100.0     # portée maximale exploitée par la caméra
BEV_LATERAL_MAX_M = 20.0    # +/- 20 m à gauche et à droite du capot
BEV_PIXELS_PAR_METRE = 4.0  # 1 pixel BEV = 25 cm (grille 160 x 388 px)

# Distances de lecture géométrique (en mètres devant la voiture)
# Adaptées à la portée visuelle réelle de la caméra (<= 100 m)
DISTANCES_REGARD = [5, 10, 20, 35, 55, 75, 100]

# Portée de vision variable simulée pendant l'entraînement PPO (m)
VISIBILITE_MIN_M = 30.0
VISIBILITE_MAX_M = 100.0

# Normalisation des entrées du Cerveau Géométrique PPO
VITESSE_MAX_ECHELLE = 200.0   # km/h (Abarth 500 / limite caméra)
COURBURE_MAX_ECHELLE = 0.2    # 1 / 5 m (rayon min 5 m)
ROTATION_MAX_ECHELLE = 2.0    # rad/s
ANGLE_MAX_ECHELLE = 45.0      # degrés
LARGEUR_REF_ECHELLE = 20.0    # m

# =====================================================================
#  5. PHYSIQUE ABARTH 500 (VALEURS PAR DÉFAUT AVANT CALIBRATION RÉELLE)
# =====================================================================
PHYSIQUE_DEFAUT = {
    "ADHERENCE_LATERALE": 9.8,      # m/s² (~1.0 g, pneus sport Abarth 500)
    "AERO_COEFF": 0.0,              # faible appui sur Abarth 500 (calibré si mesuré)
    "ACCELERATION_MAX": 4.2,        # m/s²
    "FREINAGE_MAX": 10.5,           # m/s²
    "VITESSE_MAX_KMH": 195.0,       # km/h (plafond réaliste Abarth 500)
    "EMPATTEMENT": 2.30,            # m (empattement réel Fiat/Abarth 500)
    "BRAQUAGE_MAX": 0.50,           # rad (~29°)
    "LARGEUR_VOITURE": 1.65,        # m (largeur réelle Abarth 500)
}

DUREE_UN_PAS_PHYSIQUE = 0.02        # 50 Hz
DECISIONS_PAR_SECONDE = 10          # 10 Hz
PAS_CIRCUIT = 1.0
LISSAGE_CIRCUIT = 9
RAYON_MINI_PLAUSIBLE = 5.0


def charger_physique_abarth():
    """Charge les paramètres calibrés si mesurer_adherence_abarth.py a tourné."""
    params = dict(PHYSIQUE_DEFAUT)
    if PHYSIQUE_ABARTH_PATH.is_file():
        try:
            mesure = json.loads(PHYSIQUE_ABARTH_PATH.read_text(encoding="utf-8"))
            for cle in params:
                if cle in mesure and mesure[cle] is not None:
                    params[cle] = float(mesure[cle])
        except Exception:
            pass
    return params


def assurer_dossiers():
    """Crée toute l'arborescence nécessaire dans Version_souley."""
    for d in (
        DATA_DIR,
        CAPTURES_DIR,
        ANNOTATIONS_DIR,
        MESURES_DIR,
        MODELS_DIR,
        UNET_DIR,
        PPO_DIR,
        REPORTS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
