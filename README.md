# Assetto_IA (`Version_souley`)

IA de **trajectoire optimale en temps réel** pour **Assetto Corsa** (**Abarth 500**, vue capot), conçue pour fonctionner **sans jamais connaître le circuit à l’avance** (zéro GPS, zéro fichier carte CSV).

Le système fonctionne uniquement à partir de capteurs embarqués (**caméra avant RGB + vitesse compteur + angle volant / vitesse de lacet**) et propose deux modes au choix :
- **`MODE = 'hud_direct'`** : affiche une superposition transparente temps réel (trajectoire optimale colorée `vert` accélération / `jaune` maintien / `rouge` freinage, vitesse cible et distance de visibilité) ;
- **`MODE = 'pilote_auto'`** : pilote directement la voiture via **vJoy**.

---

## Architecture du système

```mermaid
flowchart LR
    AC["Assetto Corsa (Abarth 500, vue capot)"] -->|"Image RGB (640x360)"| UNET["1. Perception : U-Net ResNet18 (3 classes)"]
    AC -->|"Vitesse + Lacet/Volant"| PPO["3. Cerveau Géométrique (PPO)"]

    UNET -->|"Masque (hors-piste / piste / vibreur)"| BEV["2. Homographie Aller (Vue de dessus en mètres)"]
    BEV -->|"ecart, angle, courbures, largeurs + distance_visibilite"| PPO

    PPO -->|"Mode HUD : Rollout futur (mètres + v_cible + freinage)"| INV["4a. Homographie Retour (mètres vers pixels)"]
    INV -->|"Ligne colorée + vitesse cible"| HUD["Overlay HUD transparent"]

    PPO -->|"Mode Pilote Auto : volant, gaz, frein"| VJOY["4b. Pont vJoy (Commande directe voiture)"]
```

### Les 4 briques clés
1. **Perception visuelle (`U-Net ResNet18`, 3 classes)** : entraînée sur base saine (ImageNet) sur 4 circuits visuellement contrastés (`imola`, `ks_laguna_seca`, `ks_barcelona`, `monza`) + data augmentation, pour segmenter `0: hors-piste`, `1: piste praticable`, `2: vibreur` sur n’importe quel circuit.
2. **Homographie aller-retour (`BEV`)** : convertit le masque caméra en une vue de dessus en mètres (0–100 m devant le capot) pour mesurer `ecart`, `angle`, `courbures`, `largeurs` et `distance_visibilite`, puis reprojette la trajectoire calculée directement sur l’Overlay HUD.
3. **Cerveau Géométrique (`PPO`, Stable-Baselines3)** : entraîné hors jeu dans un simulateur physique léger calibré sur l’Abarth 500, sur des centaines de circuits générés aléatoirement avec une **portée de vision variable (30–100 m)** afin de ralentir naturellement avant les crêtes et virages aveugles.
4. **Double mode (`HUD` / `Pilote Auto`)** : pilotable depuis un point d’entrée unique [00_Poste_de_controle.ipynb](00_Poste_de_controle.ipynb) sous l’environnement Conda `p309`.

---

## Organisation du dépôt

```text
Version_souley/
├── 00_Poste_de_controle.ipynb     # Point d'entrée unique (choix du MODE)
├── config.py                      # Réglages centralisés (Abarth 500, caméra, BEV, PPO)
├── capture/
│   ├── assetto_io.py              # Caméra BGR mémoire partagée, télémétrie embarquée, vJoy
│   ├── mesurer_adherence_abarth.py# Calibration physique réelle Abarth 500 (sans CSV)
│   ├── calibrer_homographie.py    # Calibration interactive vue capot <-> vue de dessus
│   └── capturer_images.py         # Capture auto d'images multi-circuits
├── perception/
│   ├── annoter_3classes.py        # Annotateur rapide 3 classes (hors-piste / piste / vibreur)
│   ├── unet_3classes.py           # (Phase 2) Entraînement & inférence GPU U-Net ResNet18
│   └── bev_geometrie.py           # (Phase 3) Extraction géométrique en mètres + visibilité
├── cerveau/
│   ├── generateur_circuits.py     # Générateur de circuits aléatoires (curriculum PPO)
│   ├── simulateur_abarth.py       # (Phase 4) Simulateur physique léger calibré Abarth 500
│   ├── environnement_ppo.py       # (Phase 4) Env Gymnasium à visibilité variable (30-100 m)
│   ├── entrainer_ppo.py           # (Phase 4) Entraînement PPO + évaluation multi-circuits
│   └── predicteur_rollout.py      # (Phase 4) Rollout temps réel -> trajectoire, v_cible, frein
├── hud/
│   └── overlay_hud.py             # Fenêtre transparente Windows exclue de la capture
├── data/                          # Mesures physiques, captures et annotations (non versionnés si lourds)
├── models/                        # Homographie, poids U-Net et agents PPO
└── reports/                       # Diagnostics, courbes et replays
```

---

## Feuille de route & Suivi d’avancement

> Cette liste est mise à jour au fil de l’avancement du projet.

### Phase 0 — Socle & Connexion Assetto Corsa
- [x] Création de l’arborescence propre `Version_souley` et de `config.py`
- [x] Intégration de `capture/assetto_io.py` (caméra BGR + télémétrie embarquée + `VJoySafe`)
- [x] Intégration de `hud/overlay_hud.py` (coloration gaz/maintien/frein + vitesse cible + visibilité)
- [x] Création de `00_Poste_de_controle.ipynb` et vérification de l’environnement `p309` (PyTorch CUDA RTX 3050 Ti)
- [ ] Valider `MODE = 'tester_connexion'` en jeu avec l’Abarth 500

### Phase 1 — Calibration physique (Abarth 500) & Homographie (BEV)
- [x] Scripts `capture/mesurer_adherence_abarth.py` et `capture/calibrer_homographie.py` prêts
- [ ] Rouler 4–5 tours en attaquant en Abarth 500 (`MODE = 'mesurer_adherence'`) → `data/mesures/physique_abarth500.json`
- [ ] Calibrer l’homographie sur une ligne droite plate en vue capot (`MODE = 'calibrer_homographie'`) → `models/homographie_abarth500.json`

### Phase 2 — Perception U-Net 3 classes (base saine multi-circuits)
- [x] Outils `capture/capturer_images.py` et `perception/annoter_3classes.py` prêts
- [ ] Capturer & annoter ~30–40 images sur 4 circuits contrastés (`imola`, `ks_laguna_seca`, `ks_barcelona`, `monza`)
- [ ] Coder et entraîner `perception/unet_3classes.py` (ResNet18 ImageNet + data augmentation)
- [ ] Valider l’IoU piste (> 93 %) et la généralisation sur un circuit jamais vu (`magione` / `ks_vallelunga`)

### Phase 3 — Extraction géométrique en direct (`BEV`)
- [ ] Coder `perception/bev_geometrie.py` (masque 3 classes → vue de dessus en mètres → `ecart`, `angle`, `courbures`, `largeurs`, `distance_visibilite`)
- [ ] Valider la stabilité et la latence (< 5 ms/image) sur des séquences enregistrées

### Phase 4 — Cerveau Géométrique PPO (hors jeu, circuits aléatoires)
- [x] Générateur de circuits aléatoires `cerveau/generateur_circuits.py` prêt
- [ ] Coder `simulateur_abarth.py`, `environnement_ppo.py` (visibilité variable 30–100 m), `entrainer_ppo.py` et `predicteur_rollout.py`
- [ ] Entraîner le PPO en curriculum 3 paliers (> 90 % de réussite sur circuits aléatoires inconnus)

### Phase 5 — Intégration finale (`hud_direct` + `pilote_auto`) & Évaluation
- [ ] Brancher les modes `'hud_direct'` et `'pilote_auto'` dans `00_Poste_de_controle.ipynb`
- [ ] Tester en direct sur Imola puis sur des circuits **jamais vus** (`magione`, `ks_vallelunga`, `mugello`)
- [ ] Comparer les chronos pilote humain **sans HUD vs avec HUD**

---

## Évolutions futures (après la v1)
- **Classe 4 `obstacle / véhicule`** dans le U-Net pour détecter le trafic en piste.
- **Mode « Tour 1 découverte → Tour 2 attaque »** : cartographie automatique en direct pendant le Tour 1 pour anticiper à 300–400 m (même derrière les crêtes) dès le Tour 2, toujours sans carte préalable.

---

## Démarrage rapide (environnement `p309`)

1. Activer l’environnement Conda `p309` et lancer Jupyter sur `00_Poste_de_controle.ipynb`.
2. Lancer Assetto Corsa en mode **Practice** avec l’**Abarth 500** (vue capot, fenêtre visible, plugin `sensors_par` actif).
3. Choisir le `MODE` souhaité dans la cellule **RÉGLAGES** du notebook et exécuter.
