# -*- coding: utf-8 -*-
"""Interface temps réel avec Assetto Corsa (caméra BGR, télémétrie embarquée, vJoy).

Adapté de la plomberie validée dans IA_projet_Ouarti (Capteurs_lecture & Pilotage_Assetto),
sans modifier aucun fichier original.
"""

import ast
import ctypes
import json
import socket
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

# Ajout du dossier racine Version_souley dans sys.path si lancé directement
RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import config as C


class CapteurIndisponible(RuntimeError):
    """Levée quand la fenêtre de jeu, la caméra ou la télémétrie est indisponible."""


# =====================================================================
#  1. TÉLÉMÉTRIE & MANAGEMENT (UDP 2345 / TCP 2347)
# =====================================================================

def management(command, timeout=4.0):
    """Interroge le serveur TCP du plugin (get_config ou get_static_info)."""
    if command not in ("get_config", "get_static_info"):
        raise ValueError("Commande management non supportée : " + str(command))
    with socket.create_connection((C.HOST, C.PORT_TCP), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(command.encode("ascii"))
        data = b""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and len(data) < 1024 * 1024:
            try:
                chunk = sock.recv(65536)
            except socket.timeout:
                break
            if not chunk:
                break
            data += chunk
            try:
                return json.loads(data)
            except (ValueError, UnicodeError):
                pass
            try:
                return ast.literal_eval(data.decode("utf-8"))
            except (ValueError, SyntaxError, UnicodeError):
                pass
    raise RuntimeError(f"Réponse management absente/incomplète pour {command}: {data[:150]!r}")


def open_telemetry(timeout=6.0):
    """Ouvre la connexion UDP de télémétrie avec le plugin sensors_par."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(0.30)
    sock.connect((C.HOST, C.PORT_UDP))
    end = time.monotonic() + timeout
    try:
        while time.monotonic() < end:
            sock.send(b"connect")
            try:
                data = sock.recv(2**18)
            except socket.timeout:
                continue
            if data == b"identified":
                return sock
        raise TimeoutError(
            f"Le plugin UDP {C.PORT_UDP} ne répond pas : lancer une session de conduite dans Assetto Corsa."
        )
    except Exception:
        sock.close()
        raise


def next_packet(sock, timeout=3.0, after_steps=None):
    """Lit le prochain paquet JSON de télémétrie."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            data = sock.recv(2**18)
        except socket.timeout:
            continue
        if data == b"disconnect":
            raise ConnectionError("Connexion télémétrie interrompue par le jeu.")
        if data == b"identified":
            continue
        try:
            packet = json.loads(data)
        except (ValueError, UnicodeError):
            continue
        if not isinstance(packet, dict):
            continue
        if after_steps is not None and int(packet.get("steps", -1)) <= int(after_steps):
            continue
        packet["_received_unix"] = time.time()
        return packet
    raise TimeoutError("Aucun nouvel échantillon télémétrie dans le délai imparti.")


def close_telemetry(sock):
    """Ferme proprement la socket UDP de télémétrie."""
    if sock is None:
        return
    try:
        sock.send(b"disconnect")
    except OSError:
        pass
    sock.close()


def extraire_capteurs_embarques(packet):
    """Extrait UNIQUEMENT les capteurs embarqués légitimes (zéro GPS, zéro carte).

    Retourne :
      - vitesse_kmh : vitesse compteur (km/h)
      - vitesse_ms  : vitesse (m/s)
      - lacet_rads  : vitesse de lacet (rad/s)
      - angle_volant : angle volant normalisé / brut
      - accel_lat_ms2 / accel_long_ms2 : accéléromètre (IMU) en m/s² (si présent)
      - pneus_dehors : nombre de pneus hors-piste (diagnostic uniquement)
    """
    speed_raw = float(packet.get("speed", 0.0))
    # Dans sensors_par, 'speed' est en m/s (ou parfois km/h selon client).
    # Dans IA_projet_Ouarti (TRAJECTOIRE_CONTEXTE.txt) : vitesse mesurée = 3.6 * speed.
    vitesse_ms = speed_raw
    vitesse_kmh = speed_raw * 3.6

    lacet_rads = float(packet.get("angular_velocity_y", 0.0))
    angle_volant = float(packet.get("steerAngle", packet.get("steer", 0.0)))
    # Accéléromètre (souvent en g dans AC -> converti en m/s² si besoin par le script de mesure)
    accel_x = float(packet.get("accelX", 0.0))
    accel_y = float(packet.get("accelY", 0.0))
    pneus_dehors = int(packet.get("numberOfTyresOut", 0))
    ts = float(packet.get("timestamp_unix", packet.get("_received_unix", time.time())))

    return {
        "vitesse_ms": vitesse_ms,
        "vitesse_kmh": vitesse_kmh,
        "lacet_rads": lacet_rads,
        "angle_volant": angle_volant,
        "accel_x": accel_x,
        "accel_y": accel_y,
        "pneus_dehors": pneus_dehors,
        "timestamp": ts,
    }


# =====================================================================
#  2. FENÊTRE DE JEU & CAMÉRA MÉMOIRE PARTAGÉE
# =====================================================================

def verifier_fenetre_jeu(exiger_focus=False):
    """Vérifie que la fenêtre 'Assetto Corsa' est visible et renvoie (x, y, w, h)."""
    import win32gui

    jeu = win32gui.FindWindow(None, "Assetto Corsa")
    if not jeu or win32gui.IsIconic(jeu):
        raise CapteurIndisponible("Ouvrir et afficher la fenêtre Assetto Corsa.")
    x, y = win32gui.ClientToScreen(jeu, (0, 0))
    _, _, w, h = win32gui.GetClientRect(jeu)
    if min(w, h) < 2:
        raise CapteurIndisponible("Fenêtre Assetto Corsa vide ou minimisée.")
    fg = win32gui.GetForegroundWindow()
    if exiger_focus and fg != jeu:
        raise CapteurIndisponible("Remettre Assetto Corsa au premier plan.")
    return (x, y, w, h)


def recadrer_capture(image, zone, marges=False):
    """Retire le letterbox éventuel du worker pour garder les proportions exactes."""
    _, _, largeur, hauteur = zone
    h, w = image.shape[:2]
    facteur = min(w / largeur, h / hauteur)
    nw = max(1, min(w, round(largeur * facteur)))
    nh = max(1, min(h, round(hauteur * facteur)))
    gauche = (w - nw) // 2
    haut = (h - nh) // 2
    if marges:
        rendu = image[haut : haut + nh, gauche : gauche + nw].copy()
    else:
        rendu = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    return rendu


class CameraReader:
    """Lit les images BGR temps réel depuis la mémoire partagée du plugin sensors_par."""

    def __init__(self, plugin_config, age_limit=C.CAMERA_AGE_MAX_S):
        if not plugin_config.get("screen_capture_enable"):
            raise RuntimeError("screen_capture_enable=False dans le plugin Assetto Corsa.")
        if not C.PLUGIN_SENSORS_DIR.is_dir():
            raise FileNotFoundError(f"Dossier plugin introuvable : {C.PLUGIN_SENSORS_DIR}")
        if str(C.PLUGIN_SENSORS_DIR) not in sys.path:
            sys.path.insert(0, str(C.PLUGIN_SENSORS_DIR))

        from dual_buffer import GrabberSharedMemoryDualBuffer

        self.cam = GrabberSharedMemoryDualBuffer(
            int(plugin_config["final_image_width"]),
            int(plugin_config["final_image_height"]),
            str(plugin_config["color_mode"]),
        )
        self.marges = bool(plugin_config.get("screen_capture_preserve_aspect", False))
        self.age_limit = float(age_limit)
        self.last_seq = -1
        self.zone_camera = None

    def read(self, timeout=2.0, require_new=True, exiger_focus=False):
        """Retourne (seq, timestamp, image_bgr)."""
        deadline = time.monotonic() + float(timeout)
        last_err = "Aucune image disponible"
        while time.monotonic() < deadline:
            zone = verifier_fenetre_jeu(exiger_focus=exiger_focus)
            try:
                seq, stamp, arr = self.cam.get_timed_image()
                age = time.time() - float(stamp)
                if not np.isfinite(age) or age < -0.15 or age > self.age_limit:
                    last_err = f"Image périmée (age={age:.3f} s)"
                elif require_new and int(seq) <= self.last_seq:
                    last_err = f"Image non actualisée (seq={seq})"
                else:
                    image = recadrer_capture(arr, zone, self.marges)
                    self.last_seq = int(seq)
                    self.zone_camera = zone
                    return int(seq), float(stamp), image
            except (RuntimeError, ValueError) as exc:
                last_err = str(exc)
            time.sleep(0.015)
        raise TimeoutError("Capture caméra indisponible : " + last_err)


# =====================================================================
#  3. PILOTAGE VJOY SÉCURISÉ (MODE PILOTE AUTO)
# =====================================================================

class VJoySafe:
    """Pilote local Windows vJoy avec watchdog de freinage d'urgence."""

    X = 0x30  # Volant
    Y = 0x31  # Accélérateur
    Z = 0x32  # Frein

    def __init__(self, device_id=C.VJOY_DEVICE_ID, watchdog_sec=C.VJOY_WATCHDOG_S):
        dll_path = Path(r"C:\Program Files\vJoy\x64\vJoyInterface.dll")
        if not dll_path.exists():
            raise FileNotFoundError(f"vJoy DLL introuvable : {dll_path}")
        self.dll = ctypes.CDLL(str(dll_path))
        self.device_id = int(device_id)
        self.dll.GetVJDStatus.argtypes = [ctypes.c_uint]
        self.dll.GetVJDStatus.restype = ctypes.c_int
        self.dll.AcquireVJD.argtypes = [ctypes.c_uint]
        self.dll.AcquireVJD.restype = ctypes.c_int
        self.dll.SetAxis.argtypes = [ctypes.c_long, ctypes.c_uint, ctypes.c_uint]
        self.dll.SetAxis.restype = ctypes.c_int
        self.dll.RelinquishVJD.argtypes = [ctypes.c_uint]
        self.dll.RelinquishVJD.restype = None

        status = self.dll.GetVJDStatus(self.device_id)
        if status != 1:
            raise RuntimeError(f"vJoy périphérique {self.device_id} indisponible (statut={status})")
        if not self.dll.AcquireVJD(self.device_id):
            raise RuntimeError("Échec AcquireVJD")

        self.lock = threading.Lock()
        self.active = True
        self.last_action = time.monotonic()
        self.watchdog_sec = float(watchdog_sec)
        self.last_command = {"steer": 0.0, "gas": 0.0, "brake": 1.0}
        self._set_axes(16384, 0, 32767)
        self.thread = threading.Thread(target=self._watchdog, daemon=True)
        self.thread.start()

    def _set_axes(self, x, y, z):
        with self.lock:
            for axis, value in ((self.X, x), (self.Y, y), (self.Z, z)):
                if not self.dll.SetAxis(int(value), self.device_id, axis):
                    raise RuntimeError("Échec SetAxis vJoy sur " + hex(axis))

    def envoyer(self, volant, gaz, frein):
        """Envoie volant in [-1, 1], gaz in [0, 1], frein in [0, 1] (gaz/frein exclusifs)."""
        steer = float(np.clip(volant, -1.0, 1.0))
        gas = float(np.clip(gaz, 0.0, 1.0))
        brake = float(np.clip(frein, 0.0, 1.0))
        if gas >= brake:
            brake = 0.0
        else:
            gas = 0.0
        self._set_axes(round((steer + 1.0) * 16383.5), round(gas * 32767), round(brake * 32767))
        self.last_command = {"steer": steer, "gas": gas, "brake": brake}
        self.last_action = time.monotonic()

    def frein_urgence(self):
        if self.active:
            self._set_axes(16384, 0, 32767)
            self.last_command = {"steer": 0.0, "gas": 0.0, "brake": 1.0}
            self.last_action = time.monotonic()

    def _watchdog(self):
        while self.active:
            if time.monotonic() - self.last_action > self.watchdog_sec:
                try:
                    self.frein_urgence()
                except Exception:
                    pass
            time.sleep(0.06)

    def close(self):
        if not self.active:
            return
        try:
            self.frein_urgence()
        finally:
            self.active = False
            self.thread.join(timeout=0.3)
            self.dll.RelinquishVJD(self.device_id)


# =====================================================================
#  4. DIAGNOSTIC RAPIDE DE CONNEXION
# =====================================================================

def tester_connexion(tester_vjoy=False):
    """Vérifie en une fois TCP management, UDP télémétrie, caméra et optionnellement vJoy."""
    print("=== Test connexion Assetto Corsa (Version_souley) ===")
    cfg = management("get_config")
    infos = management("get_static_info")
    print(f"  Voiture : {infos.get('CarModel', '?')} | Circuit : {infos.get('TrackName', '?')}")
    print(
        f"  Caméra plugin : enable={cfg.get('screen_capture_enable')} "
        f"{cfg.get('final_image_width')}x{cfg.get('final_image_height')} ({cfg.get('color_mode')})"
    )

    sock = open_telemetry()
    try:
        pkt = next_packet(sock)
        cap = extraire_capteurs_embarques(pkt)
        print(
            f"  Télémétrie OK : vitesse={cap['vitesse_kmh']:.1f} km/h | "
            f"lacet={cap['lacet_rads']:.3f} rad/s | pneus_dehors={cap['pneus_dehors']}"
        )
    finally:
        close_telemetry(sock)

    cam = CameraReader(cfg)
    seq, stamp, img = cam.read(timeout=3.0, require_new=False)
    print(f"  Caméra OK : seq={seq} | shape={img.shape} | dtype={img.dtype}")

    if tester_vjoy:
        vj = VJoySafe()
        try:
            vj.envoyer(0.0, 0.0, 0.0)
            print("  vJoy OK : périphérique acquis et testé.")
        finally:
            vj.close()

    print("=== Connexion complète validée ===")
    return True


if __name__ == "__main__":
    tester_connexion(tester_vjoy=False)
