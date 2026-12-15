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

from entrainer_gru import Normaliseur, construire_modele, predire
from entrainer_svm import remplir_manquants
from extraire_keypoints import assurer_modeles, creer_detecteur, traiter_video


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
        self.modele = construire_modele(cfg.get("architecture", "gru"), cfg.get("entree", 149), cfg["cachee"],
                                        len(self.classes), cfg["couches"], cfg["dropout"], cfg["bi"])
        self.modele.load_state_dict(d["etat"])
        self.modele.eval()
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
        self._verrou = threading.Lock()  # MediaPipe ne doit traiter qu'une vidéo à la fois

    traduction_externe = None  # fonction mot -> (fr, ar), par ex. lue dans la base de SIGNLangage

    def traduction(self, mot: str):
        if self.traduction_externe is not None:
            fr, ar = self.traduction_externe(mot)
            return {"mot": mot, "fr": fr or "", "ar": ar or ""}
        fr, ar = self.traductions.get(mot, ("", ""))
        return {"mot": mot, "fr": fr, "ar": ar}

    def reconnaitre(self, chemin_video, top: int = 3, avec_sequence: bool = False) -> dict:
        t0 = time.time()
        with self._verrou:
            seq = traiter_video(self.det, Path(chemin_video), self.images)
        brute = seq
        if self.remplir:
            seq = remplir_manquants(seq)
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
            res["_sequence"] = brute  # séquence brute (32 x 149) pour le coach ; à retirer avant de répondre au client
        return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("modele")
    p.add_argument("video")
    p.add_argument("--dictionnaire", default="dictionnaire.csv")
    p.add_argument("--simule", action="store_true", help="faux détecteur (tests sans MediaPipe)")
    a = p.parse_args()
    r = Reconnaisseur(a.modele, a.dictionnaire, simule=a.simule)
    print(json.dumps(r.reconnaitre(a.video), indent=2, ensure_ascii=False))
