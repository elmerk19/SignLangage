"""SIGNLangage Coach : compare un signe filmé aux vidéos de référence du même mot (DTW) et donne des conseils techniques.

DTW (Dynamic Time Warping) : mesure la ressemblance entre deux mouvements en les alignant dans le temps,
donc sans pénaliser un geste un peu plus lent ou plus rapide.
Le score n'est PAS un seuil arbitraire : on classe tous les mots du vocabulaire selon leur ressemblance avec la
vidéo de l'utilisateur ; « similarité » = position du mot visé dans ce classement (100 = le plus proche de tous).
Limites : ce sont des indications techniques sur les mouvements et la visibilité des mains. Elles ne jugent ni la
grammaire ni la qualité linguistique du signe. Sur des vidéos très différentes de WLASL (angle, fond), elles
sont moins fiables.
"""
import csv
from pathlib import Path

import numpy as np

from entrainer_svm import remplir_manquants


def dtw(a: np.ndarray, b: np.ndarray) -> float:
    """Distance DTW normalisée entre deux séquences (images x valeurs)."""
    n, m = len(a), len(b)
    cout = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1))
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        Di, Dp, ci = D[i], D[i - 1], cout[i - 1]
        for j in range(1, m + 1):
            Di[j] = ci[j - 1] + min(Dp[j], Di[j - 1], Dp[j - 1])
    return float(D[n, m] / (n + m))


def _vitesse(seq: np.ndarray) -> float:
    return float(np.abs(np.diff(seq[:, :-2], axis=0)).mean())


class Coach:
    def __init__(self, dossier_wlasl, mots, dossier_kp="keypoints", max_par_mot=8):
        self.refs, self.stats = {}, {}
        racine = Path(dossier_wlasl)
        mots = set(mots)
        labels = racine / "labels.csv"
        if not labels.exists():
            return
        with open(labels, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                m = r["mot"]
                chemin = racine / dossier_kp / f"{r['video']}.npy"
                if m in mots and len(self.refs.get(m, [])) < max_par_mot and chemin.exists():
                    brut = np.load(chemin).astype(np.float32)
                    self.refs.setdefault(m, []).append(remplir_manquants(brut)[:, :-2])
                    self.stats.setdefault(m, []).append((float(brut[:, -2].mean()), float(brut[:, -1].mean()), _vitesse(brut)))
        self.stats = {m: tuple(np.mean(v, axis=0)) for m, v in self.stats.items()}

    @property
    def disponible(self) -> bool:
        return bool(self.refs)

    def evaluer(self, seq_brute: np.ndarray, mot_cible: str):
        """seq_brute : séquence (32, 149) sortie de MediaPipe, avant remplissage. Retourne un dict ou None."""
        if mot_cible not in self.refs:
            return None
        seq = remplir_manquants(seq_brute)[:, :-2]
        distances = {m: min(dtw(seq, r) for r in refs) for m, refs in self.refs.items()}
        classement = sorted(distances, key=distances.get)
        rang = classement.index(mot_cible) + 1
        n = len(classement)
        similarite = 100 if n == 1 else round(100 * (1 - (rang - 1) / (n - 1)))
        g, d, v = float(seq_brute[:, -2].mean()), float(seq_brute[:, -1].mean()), _vitesse(seq_brute)
        rg, rd, rv = self.stats[mot_cible]
        conseils = []
        if max(g, d) < 0.5:
            conseils.append(f"Tes mains ne sont visibles que sur {round(100 * max(g, d))} % des images : place-les bien devant la caméra, avec une bonne lumière.")
        if rg > 0.5 and g < 0.3:
            conseils.append("Les vidéos de référence utilisent aussi la main gauche ; elle est peu visible dans ta vidéo.")
        if rd > 0.5 and d < 0.3:
            conseils.append("Les vidéos de référence utilisent aussi la main droite ; elle est peu visible dans ta vidéo.")
        if rv > 0 and v / rv < 0.5:
            conseils.append("Ton mouvement est plus petit ou plus lent que sur les vidéos de référence.")
        elif rv > 0 and v / rv > 2.0:
            conseils.append("Ton mouvement est plus ample ou plus rapide que sur les vidéos de référence.")
        if not conseils:
            conseils.append("Aucun problème technique repéré (visibilité des mains, amplitude du mouvement).")
        return {"mot_cible": mot_cible, "similarite": similarite, "rang_dtw": rang, "sur": n,
                "mot_le_plus_proche": classement[0], "conseils": conseils,
                "avertissement": "Indications techniques seulement : elles ne jugent pas la qualité linguistique du signe."}
