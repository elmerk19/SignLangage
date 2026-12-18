"""Module de reconnaissance : vidéo -> points clés -> GRU -> mots les plus probables avec traductions.

Utilisé par api.py. Test en ligne de commande :
    python reconnaissance.py WLASL/resultats_gru_30mots_remplir/modele_gru.pt ma_video.mp4
    python reconnaissance.py MODELE.pt VIDEO.mp4 --dictionnaire dictionnaire.csv

Les fichiers entrainer_gru.py, entrainer_svm.py et extraire_keypoints.py doivent être dans le même dossier.
Le modèle .pt est un fichier créé par entrainer_gru.py (on le recharge avec weights_only=False : n'ouvre
que des modèles que tu as toi-même entraînés).
"""
import argparse
import csv
import json
import threading
import time
from pathlib import Path

import numpy as np
import torch

from entrainer_gru import Normaliseur, charger_modele, predire
from entrainer_svm import remplir_manquants
from extraire_keypoints import assurer_modeles, creer_detecteur, traiter_video, vecteur_image


def lire_dictionnaire(chemin) -> dict:
    """Lit dictionnaire.csv (colonnes mot_en, mot_fr, mot_ar). Retourne {mot_en: (fr, ar)}."""
    if not chemin or not Path(chemin).exists():
        return {}
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return {r["mot_en"]: (r.get("mot_fr", ""), r.get("mot_ar", "")) for r in csv.DictReader(f)}


class Reconnaisseur:
    def __init__(self, chemin_modele, chemin_dictionnaire=None, dossier_modeles="modeles",
                 simule=False, seuil_confiance=0.30):
        d = torch.load(chemin_modele, map_location="cpu", weights_only=False)
        cfg = d["config"]
        self.classes = d["classes"]
        self.modele = charger_modele(d)  # un réseau, ou un ensemble de réseaux
        self.norm = Normaliseur.depuis(d["normalisation"])
        self.remplir = cfg.get("remplir", False)
        self.images = cfg.get("images", 32)
        self.seuil = seuil_confiance
        self.temperature, self.score = 1.0, "msp"
        cal = Path(chemin_modele).parent / "calibration.json"  # créé par calibrer_rejet.py
        self.calibre = cal.exists()
        if self.calibre:
            c = json.loads(cal.read_text(encoding="utf-8"))
            self.temperature, self.score, self.seuil = c["temperature"], c["score"], c["seuil"]
        self.traductions = lire_dictionnaire(chemin_dictionnaire)
        opts = {"images": self.images, "modeles": dossier_modeles, "sans_pose": False,
                "simule": simule, "suivi": False}
        if not simule:
            assurer_modeles(Path(dossier_modeles), False)
        self.det = creer_detecteur(opts)
        self.det_direct = self.det
        self._ts_direct = 0
        if not simule:
            try:
                self.det_direct = creer_detecteur(opts, video=True)
            except Exception:
                self.det_direct = self.det
        self._verrou = threading.Lock()  # MediaPipe ne doit traiter qu'une vidéo à la fois

    traduction_externe = None  # fonction mot -> (fr, ar), par ex. lue dans la base de SIGNLangage

    def traduction(self, mot: str):
        if self.traduction_externe is not None:
            fr, ar = self.traduction_externe(mot)
            return {"mot": mot, "fr": fr or "", "ar": ar or ""}
        fr, ar = self.traductions.get(mot, ("", ""))
        return {"mot": mot, "fr": fr, "ar": ar}

    def depuis_sequence(self, seq: np.ndarray, top: int = 3, avec_sequence: bool = False, t0=None) -> dict:
        """Classe une séquence (T, 149) déjà extraite (vidéo fichier ou tampon temps réel)."""
        t0 = time.time() if t0 is None else t0
        brute = seq
        if self.remplir:
            seq = remplir_manquants(seq)
        if len(seq) != self.images:
            idx = np.linspace(0, len(seq) - 1, self.images).round().astype(int)
            seq = seq[idx]
        logits = predire(self.modele, seq[None].astype(np.float32), self.norm)[0]
        z = logits / self.temperature
        e = np.exp(z - z.max())
        proba = e / e.sum()
        meilleurs = np.argsort(-proba)[:top]
        tri = np.sort(proba)
        score = float(tri[-1] - tri[-2]) if self.score == "marge" else float(tri[-1])
        predictions = [{**self.traduction(self.classes[i]), "confiance": round(float(proba[i]), 4)} for i in meilleurs]
        taux_g, taux_d = float(seq[:, -2].mean()), float(seq[:, -1].mean())
        avertissement = None
        if max(taux_g, taux_d) < 0.05:
            avertissement = "Aucune main détectée : vérifie que les mains sont visibles et bien éclairées."
        res = {
            "predictions": predictions,
            "incertain": bool(score < self.seuil) or avertissement is not None,
            "score": round(score, 4),
            "seuil": self.seuil,
            "calibre": self.calibre,
            "avertissement": avertissement,
            "taux_main_gauche": round(taux_g, 3),
            "taux_main_droite": round(taux_d, 3),
            "duree_ms": round((time.time() - t0) * 1000),
        }
        if avec_sequence:
            res["_sequence"] = brute
        return res

    def reconnaitre(self, chemin_video, top: int = 3, avec_sequence: bool = False) -> dict:
        t0 = time.time()
        with self._verrou:
            seq = traiter_video(self.det, Path(chemin_video), self.images)
        return self.depuis_sequence(seq, top=top, avec_sequence=avec_sequence, t0=t0)

    def nouveau_tampon(self):
        return TamponDirect(self.images)

    def ajouter_direct(self, tampon, frame):
        """Ajoute une image webcam au tampon (suivi temporel si le détecteur vidéo est là)."""
        with self._verrou:
            det = self.det_direct
            if getattr(det, "video", False):
                self._ts_direct += 33
                mains, pose = det.points(frame, self._ts_direct)
            else:
                mains, pose = det.points(frame)
            tampon.ajouter_points(mains, pose)


class TamponDirect:
    """Fenêtre glissante de points clés pour la reconnaissance en continu."""

    def __init__(self, images: int = 32):
        self.images = images
        self.trames = []
        self.ref = [np.array([0.5, 0.5], dtype=np.float32), 0.3]

    def ajouter(self, det, frame_bgr):
        self.ajouter_points(*det.points(frame_bgr))

    def ajouter_points(self, mains, pose):
        self.trames.append(vecteur_image(mains, pose, self.ref))
        if len(self.trames) > self.images:
            self.trames = self.trames[-self.images:]

    def pret(self) -> bool:
        return len(self.trames) >= max(8, self.images // 2)

    def sequence(self) -> np.ndarray:
        arr = np.stack(self.trames).astype(np.float32)
        if len(arr) >= self.images:
            return arr[-self.images:]
        idx = np.linspace(0, len(arr) - 1, self.images).round().astype(int)
        return arr[idx]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("modele")
    p.add_argument("video")
    p.add_argument("--dictionnaire", default="dictionnaire.csv")
    p.add_argument("--simule", action="store_true", help="faux détecteur (tests sans MediaPipe)")
    a = p.parse_args()
    r = Reconnaisseur(a.modele, a.dictionnaire, simule=a.simule)
    print(json.dumps(r.reconnaitre(a.video), indent=2, ensure_ascii=False))
