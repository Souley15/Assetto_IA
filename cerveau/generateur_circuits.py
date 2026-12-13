# -*- coding: utf-8 -*-
"""Générateur de circuits aléatoires pour entraîner la généralisation (zéro par-cœur).

Adapté de approche-geometrique-f1/code/simulateur/generateur.py avec paramètres
de rayon minimum réglables pour le curriculum en 3 paliers.
"""

import sys
from pathlib import Path
import numpy as np

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import config as C


class CircuitGenere:
    """Circuit fermé généré aléatoirement, avec courbure et largeur en tout point."""

    def __init__(
        self,
        graine=None,
        pas=C.PAS_CIRCUIT,
        lissage=C.LISSAGE_CIRCUIT,
        rayon_mini_min=12.0,
        rayon_mini_max=100.0,
        longueur_min=1500.0,
        longueur_max=5500.0,
        largeur_min=9.0,
        largeur_max=16.0,
        ondulations=(2, 7),
    ):
        self.nom = f"aleatoire_{graine if graine is not None else '?'}"
        self.pas = float(pas)
        self.lissage = int(lissage)
        self.graine = graine
        self.rayon_mini_min = float(rayon_mini_min)
        self.rayon_mini_max = float(rayon_mini_max)
        self.longueur_min = float(longueur_min)
        self.longueur_max = float(longueur_max)
        self.largeur_min = float(largeur_min)
        self.largeur_max = float(largeur_max)
        self.ondulations = ondulations
        self._fabriquer()

    def _un_essai(self, rng):
        rayon_moyen = rng.uniform(self.longueur_min, self.longueur_max) / (2 * np.pi)
        n = 2000
        theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
        rayon = np.ones(n) * rayon_moyen
        combien = int(rng.integers(self.ondulations[0], self.ondulations[1] + 1))
        for _ in range(combien):
            tours = int(rng.integers(1, 8))
            ampleur = rng.uniform(0.05, 0.45) / np.sqrt(tours)
            phase = rng.uniform(0, 2 * np.pi)
            rayon += rayon_moyen * ampleur * np.sin(tours * theta + phase)

        x = rayon * np.cos(theta)
        y = rayon * np.sin(theta)

        larg = np.ones(n) * rng.uniform(self.largeur_min, self.largeur_max)
        for _ in range(2):
            tours = int(rng.integers(1, 4))
            larg += rng.uniform(-1.5, 1.5) * np.sin(tours * theta + rng.uniform(0, 6.28))
        larg = np.clip(larg, self.largeur_min, self.largeur_max)
        return x, y, larg

    def _fabriquer(self):
        rng = np.random.default_rng(self.graine)
        for tentative in range(300):
            x, y, larg = self._un_essai(rng)
            d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
            d = np.append(d, d[-1] + np.hypot(x[0] - x[-1], y[0] - y[-1]))
            xf = np.append(x, x[0])
            yf = np.append(y, y[0])
            lf = np.append(larg, larg[0])

            longueur = float(d[-1])
            if not (self.longueur_min <= longueur <= self.longueur_max):
                continue

            s = np.arange(0.0, longueur, self.pas)
            xs = self._lisser(np.interp(s, d, xf))
            ys = self._lisser(np.interp(s, d, yf))
            ws = np.interp(s, d, lf)

            k, cap = self._courbure(xs, ys)
            rayon_mini = 1.0 / max(float(np.abs(k).max()), 1e-9)
            if not (self.rayon_mini_min <= rayon_mini <= self.rayon_mini_max):
                continue
            if self._se_recoupe(xs, ys, ws):
                continue

            self.longueur = longueur
            self.s, self.x, self.y, self.w = s, xs, ys, ws
            self.k, self.cap = k, cap
            self.tentatives = tentative + 1
            return

        raise RuntimeError(
            f"Aucun tracé valide trouvé en 300 tentatives (R in [{self.rayon_mini_min}, {self.rayon_mini_max}])."
        )

    def _courbure(self, x, y):
        dx1, dy1 = np.gradient(x), np.gradient(y)
        dx2, dy2 = np.gradient(dx1), np.gradient(dy1)
        k = (dx1 * dy2 - dy1 * dx2) / np.maximum((dx1**2 + dy1**2) ** 1.5, 1e-9)
        k_max = 1.0 / C.RAYON_MINI_PLAUSIBLE
        return np.clip(k, -k_max, k_max), np.arctan2(dy1, dx1)

    def _se_recoupe(self, x, y, w):
        pas = 10
        px, py = x[::pas], y[::pas]
        n = len(px)
        dx = px[:, None] - px[None, :]
        dy = py[:, None] - py[None, :]
        dist = np.hypot(dx, dy)
        i = np.arange(n)
        ecart = np.abs(i[:, None] - i[None, :])
        ecart = np.minimum(ecart, n - ecart)
        loin = ecart > (n // 8)
        if not loin.any():
            return False
        return bool((dist[loin] < w.max() * 1.5).any())

    def _lisser(self, v):
        n = self.lissage
        if n <= 1:
            return v
        noyau = np.ones(n) / n
        return np.convolve(np.concatenate([v[-n:], v, v[:n]]), noyau, mode="same")[n:-n]

    def _case(self, s, devant=0.0):
        return int(((s + devant) % self.longueur) / self.pas) % len(self.s)

    def courbure(self, s, devant=0.0):
        return float(self.k[self._case(s, devant)])

    def courbure_max(self, s, de, a):
        i, j = self._case(s, de), self._case(s, a)
        bout = self.k[i:j] if j > i else np.concatenate([self.k[i:], self.k[:j]])
        if len(bout) == 0:
            return float(self.k[i])
        return float(bout[int(np.argmax(np.abs(bout)))])

    def largeur(self, s, devant=0.0):
        return float(self.w[self._case(s, devant)])

    def point(self, s, devant=0.0):
        i = self._case(s, devant)
        return float(self.x[i]), float(self.y[i])

    def direction(self, s, devant=0.0):
        return float(self.cap[self._case(s, devant)])

    def rayon_mini(self):
        return 1.0 / max(float(np.abs(self.k).max()), 1e-9)

    def __repr__(self):
        return (
            f"<CircuitGenere {self.nom}: {self.longueur:.0f} m, "
            f"largeur {self.w.min():.1f}-{self.w.max():.1f} m, R_min={self.rayon_mini():.0f} m>"
        )
