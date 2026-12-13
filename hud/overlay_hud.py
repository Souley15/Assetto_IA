# -*- coding: utf-8 -*-
"""Overlay HUD transparent temps réel pour Version_souley.

Inspiré de OverlayTrajectoire (IA_projet_Ouarti), enrichi pour l'approche hybride :
  - Coloration par segment selon la commande prédite :
      * Vert  (#00f29b) : accélération / pleine charge
      * Jaune (#ffd200) : maintien / lâcher de gaz
      * Rouge (#ff3b30) : zone de freinage active
  - Affichage de la vitesse mesurée vs vitesse cible optimale + distance de visibilité
  - Exclusion de capture Windows (SetWindowDisplayAffinity) pour que l'U-Net ne voie jamais le HUD.
"""

import ctypes
import sys
import cv2
import numpy as np


COULEURS_HEX = {
    "gaz": "#00f29b",
    "maintien": "#ffd200",
    "frein": "#ff3b30",
}

COULEURS_BGR = {
    "gaz": (155, 242, 0),
    "maintien": (0, 210, 255),
    "frein": (48, 59, 255),
}


def classer_phase(gaz, frein):
    """Classe un point de trajectoire en 'frein', 'maintien' ou 'gaz'."""
    if frein > 0.15:
        return "frein"
    if gaz > 0.45:
        return "gaz"
    return "maintien"


def dessiner_hud_image(
    image,
    xy_norm=None,
    phases=None,
    vitesse_kmh=None,
    vitesse_cible_kmh=None,
    visibilite_m=None,
    message=None,
    mode_label="HUD",
):
    """Dessine le HUD hybride directement sur une image BGR (pour notebook / replay)."""
    rendu = image.copy()
    if rendu.ndim == 2:
        rendu = cv2.cvtColor(rendu, cv2.COLOR_GRAY2BGR)
    h, w = rendu.shape[:2]

    if xy_norm is not None and len(xy_norm) >= 2:
        pts = np.rint(np.asarray(xy_norm, dtype=np.float32) * [w - 1, h - 1]).astype(np.int32)
        for i in range(len(pts) - 1):
            phase = phases[i] if (phases is not None and i < len(phases)) else "gaz"
            couleur = COULEURS_BGR.get(phase, COULEURS_BGR["gaz"])
            cv2.line(rendu, tuple(pts[i]), tuple(pts[i + 1]), couleur, 4, cv2.LINE_AA)
        cv2.circle(rendu, tuple(pts[-1]), 5, (102, 209, 255), -1, cv2.LINE_AA)

    # Bandeau infos en haut
    infos = [mode_label]
    if vitesse_kmh is not None:
        infos.append(f"V: {vitesse_kmh:5.1f} km/h")
    if vitesse_cible_kmh is not None:
        infos.append(f"Cible: {vitesse_cible_kmh:5.1f} km/h")
    if visibilite_m is not None:
        infos.append(f"Visi: {visibilite_m:3.0f} m")

    texte_haut = " | ".join(infos)
    cv2.putText(rendu, texte_haut, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(rendu, texte_haut, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

    alerte_frein = (
        phases is not None
        and any(p == "frein" for p in phases[:3])
        and vitesse_kmh is not None
        and vitesse_cible_kmh is not None
        and vitesse_kmh > vitesse_cible_kmh + 8.0
    )
    if alerte_frein:
        cv2.putText(rendu, "FREINER", (w // 2 - 55, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(
            rendu, "FREINER", (w // 2 - 55, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.85, COULEURS_BGR["frein"], 2, cv2.LINE_AA
        )

    if message:
        cv2.putText(rendu, message, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(rendu, message, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 210, 255), 2, cv2.LINE_AA)

    return rendu


class OverlayHUD:
    """Fenêtre Windows transparente alignée sur Assetto Corsa, exclue de la capture caméra."""

    def __init__(self):
        import tkinter as tk
        import win32con
        import win32gui
        from ctypes import wintypes

        if sys.getwindowsversion().build < 19041:
            raise RuntimeError("Windows 10 build >= 19041 requis pour l'exclusion de capture.")

        self.win32con = win32con
        self.gui = win32gui
        self.fenetre = tk.Tk()
        try:
            self.fenetre.withdraw()
            self.fenetre.overrideredirect(True)
            self.fenetre.attributes("-topmost", True)
            self.fenetre.configure(bg="#010101")
            self.fenetre.attributes("-transparentcolor", "#010101")
            self.canvas = tk.Canvas(self.fenetre, bg="#010101", highlightthickness=0)
            self.canvas.pack(fill="both", expand=True)
            self.fenetre.geometry("1x1+0+0")
            self.fenetre.update_idletasks()

            self.hwnd = win32gui.GetAncestor(self.fenetre.winfo_id(), 2)
            style = win32gui.GetWindowLong(self.hwnd, win32con.GWL_EXSTYLE)
            win32gui.SetWindowLong(
                self.hwnd,
                win32con.GWL_EXSTYLE,
                style | win32con.WS_EX_TRANSPARENT | win32con.WS_EX_LAYERED | 0x08000000,
            )

            exclure = ctypes.windll.user32.SetWindowDisplayAffinity
            exclure.argtypes = (wintypes.HWND, wintypes.DWORD)
            if not exclure(self.hwnd, 0x11):  # WDA_EXCLUDEFROMCAPTURE
                raise RuntimeError("Windows refuse d'exclure le HUD de la capture caméra.")
            self.zone = None
        except BaseException:
            self.fermer()
            raise

    def _aligner_sur_jeu(self):
        jeu = self.gui.FindWindow(None, "Assetto Corsa")
        if not jeu:
            self.effacer()
            return None
        x, y = self.gui.ClientToScreen(jeu, (0, 0))
        _, _, w, h = self.gui.GetClientRect(jeu)
        if min(w, h) < 2:
            self.effacer()
            return None
        if self.zone != (x, y, w, h):
            self.fenetre.deiconify()
            self.gui.SetWindowPos(
                self.hwnd,
                self.win32con.HWND_TOPMOST,
                x,
                y,
                w,
                h,
                self.win32con.SWP_NOACTIVATE | self.win32con.SWP_SHOWWINDOW,
            )
            self.zone = (x, y, w, h)
        return w, h

    def tracer(
        self,
        xy_norm=None,
        phases=None,
        vitesse_kmh=None,
        vitesse_cible_kmh=None,
        visibilite_m=None,
        message=None,
        mode_label="HUD",
    ):
        taille = self._aligner_sur_jeu()
        if taille is None:
            return
        w, h = taille
        self.canvas.delete("all")

        if xy_norm is not None and len(xy_norm) >= 2:
            pts = np.rint(np.asarray(xy_norm, dtype=np.float32) * [w - 1, h - 1]).astype(int)
            for i in range(len(pts) - 1):
                phase = phases[i] if (phases is not None and i < len(phases)) else "gaz"
                couleur = COULEURS_HEX.get(phase, COULEURS_HEX["gaz"])
                self.canvas.create_line(
                    int(pts[i, 0]),
                    int(pts[i, 1]),
                    int(pts[i + 1, 0]),
                    int(pts[i + 1, 1]),
                    fill=couleur,
                    width=5,
                )
            px, py = int(pts[-1, 0]), int(pts[-1, 1])
            self.canvas.create_oval(px - 5, py - 5, px + 5, py + 5, fill="#ffd166", outline="")

        infos = [mode_label]
        if vitesse_kmh is not None:
            infos.append(f"{vitesse_kmh:.0f} km/h")
        if vitesse_cible_kmh is not None:
            infos.append(f"Cible {vitesse_cible_kmh:.0f} km/h")
        if visibilite_m is not None:
            infos.append(f"Visi {visibilite_m:.0f} m")
        self.canvas.create_text(w // 2, 26, text="  |  ".join(infos), fill="white", font=("Arial", 14, "bold"))

        alerte_frein = (
            phases is not None
            and any(p == "frein" for p in phases[:3])
            and vitesse_kmh is not None
            and vitesse_cible_kmh is not None
            and vitesse_kmh > vitesse_cible_kmh + 8.0
        )
        if alerte_frein:
            self.canvas.create_text(w // 2, 62, text="FREINER", fill=COULEURS_HEX["frein"], font=("Arial", 22, "bold"))

        if message:
            self.canvas.create_text(w // 2, 92, text=message, fill="#ffd200", font=("Arial", 15, "bold"))

        self.fenetre.update()

    def effacer(self):
        self.fenetre.withdraw()
        self.fenetre.update()
        self.zone = None

    def fermer(self):
        try:
            self.fenetre.destroy()
        except Exception:
            pass
