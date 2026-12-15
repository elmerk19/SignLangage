"""Modèle principal : réseau GRU sur les séquences de points clés (CPU, PyTorch).

Installation : python -m pip install torch scikit-learn numpy matplotlib
Exemples :
    python entrainer_gru.py --mots 30 --min-videos 8 --remplir                # même répartition que le SVM
    python entrainer_gru.py --mots 100 --min-videos 6 --remplir               # 100 mots
    python entrainer_gru.py --mots 100 --min-videos 6 --remplir --cv 5        # validation croisée en 5 plis

Ce script réutilise charger, repartir et remplir_manquants de entrainer_svm.py (mets les deux fichiers
dans le même dossier) : le GRU et le SVM sont donc comparés sur exactement les mêmes vidéos.

Modèle : 1 couche GRU (taille cachée 64), puis moyenne et maximum des sorties sur tout le temps,
dropout et couche linéaire vers les mots. Option --bi : GRU bidirectionnel.
Entrées : séquences (32 images, 149 valeurs). Les valeurs extrêmes sont écrêtées (1er et 99e centile du
train), puis normalisées (moyenne et écart-type du train), puis bornées entre -5 et 5.
Augmentation (train seulement, désactivable avec --sans-aug) : déformation du temps,
changement d'échelle, petit bruit sur les coordonnées.
Arrêt anticipé : sur la perte de validation, jamais avant --min-epoques. On garde les meilleurs poids.

Sortie : WLASL/resultats_gru_<N>mots/ avec metrics.json, modele_gru.pt, courbe_apprentissage.png,
         confusions_frequentes.csv (+ confusion_matrix.png si <= 40 mots)
         Avec --cv : WLASL/resultats_gru_<N>mots_cv<K>/cv_resultats.json
"""
import argparse
import csv
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from torch import nn

from entrainer_svm import charger, remplir_manquants, repartir


class Normaliseur:
    """Écrête aux centiles 1 et 99 du train, centre et réduit, puis borne à [-5, 5]."""

    def __init__(self, Xtr):
        trames = Xtr.reshape(-1, Xtr.shape[2])
        self.lo, self.hi = np.percentile(trames, [1, 99], axis=0)
        c = np.clip(trames, self.lo, self.hi)
        self.mu = c.mean(axis=0)
        self.sd = c.std(axis=0) + 1e-6

    @classmethod
    def depuis(cls, p: dict):
        """Recrée le normaliseur à partir des valeurs sauvegardées avec le modèle."""
        n = cls.__new__(cls)
        n.lo, n.hi, n.mu, n.sd = p["lo"], p["hi"], p["mu"], p["sd"]
        return n

    def __call__(self, X):
        z = (np.clip(X, self.lo, self.hi) - self.mu) / self.sd
        return np.clip(z, -5, 5).astype(np.float32)


class ModeleGRU(nn.Module):
    def __init__(self, entree: int, cachee: int, nb_classes: int, couches: int = 1,
                 dropout: float = 0.3, bi: bool = False):
        super().__init__()
        self.gru = nn.GRU(entree, cachee, num_layers=couches, batch_first=True, bidirectional=bi,
                          dropout=dropout if couches > 1 else 0.0)
        sortie = cachee * (2 if bi else 1)
        self.drop = nn.Dropout(dropout)
        self.sortie = nn.Linear(2 * sortie, nb_classes)

    def forward(self, x):
        h, _ = self.gru(x)  # (batch, temps, cachée) : une sortie par image
        resume = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=1)  # tout le mouvement, pas seulement la fin
        return self.sortie(self.drop(resume))


class ModeleCNN1D(nn.Module):
    """3 convolutions sur le temps, puis moyenne et maximum sur tout le mouvement."""

    def __init__(self, entree, cachee, nb_classes, dropout=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(entree, cachee, 5, padding=2), nn.BatchNorm1d(cachee), nn.ReLU(),
            nn.Conv1d(cachee, cachee, 5, padding=2), nn.BatchNorm1d(cachee), nn.ReLU(),
            nn.Conv1d(cachee, cachee, 3, padding=1), nn.BatchNorm1d(cachee), nn.ReLU())
        self.drop = nn.Dropout(dropout)
        self.sortie = nn.Linear(2 * cachee, nb_classes)

    def forward(self, x):
        h = self.conv(x.transpose(1, 2))  # (batch, cachée, temps)
        return self.sortie(self.drop(torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)))


class ModeleTransformer(nn.Module):
    """Transformer léger : 2 couches d'attention sur les 32 images, avec position apprise."""

    def __init__(self, entree, d, nb_classes, dropout=0.3, couches=2, tetes=4, longueur=64):
        super().__init__()
        self.proj = nn.Linear(entree, d)
        self.pos = nn.Parameter(torch.randn(1, longueur, d) * 0.02)
        couche = nn.TransformerEncoderLayer(d, tetes, dim_feedforward=2 * d, dropout=dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(couche, couches, enable_nested_tensor=False)
        self.drop = nn.Dropout(dropout)
        self.sortie = nn.Linear(2 * d, nb_classes)

    def forward(self, x):
        h = self.enc(self.proj(x) + self.pos[:, :x.shape[1]])
        return self.sortie(self.drop(torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=1)))


def construire_modele(architecture, entree, cachee, nb_classes, couches=1, dropout=0.3, bi=False):
    """Crée le réseau demandé : gru, cnn1d ou transformer (utilisé par l'entraînement, la calibration et l'API)."""
    if architecture == "cnn1d":
        return ModeleCNN1D(entree, cachee, nb_classes, dropout)
    if architecture == "transformer":
        return ModeleTransformer(entree, cachee, nb_classes, dropout)
    return ModeleGRU(entree, cachee, nb_classes, couches, dropout, bi)


def augmenter(seq: np.ndarray, rng: np.random.Generator, bruit=0.02, echelle=0.1) -> np.ndarray:
    """Déformation du temps (on garde 70 à 100 % de la séquence, puis on la ré-étire),
    changement d'échelle et petit bruit. Les 2 indicateurs de présence ne sont pas touchés."""
    T = len(seq)
    longueur = rng.uniform(0.7, 1.0) * (T - 1)
    debut = rng.uniform(0, (T - 1) - longueur)
    pos = np.linspace(debut, debut + longueur, T)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (pos - lo)[:, None]
    s = (1 - w) * seq[lo] + w * seq[hi]
    coord = s[:, :-2]
    nouveau = coord * rng.uniform(1 - echelle, 1 + echelle) + rng.normal(0, bruit, coord.shape)
    s[:, :-2] = np.where(coord != 0, nouveau, 0.0)  # les zéros (main absente) restent des zéros
    return s.astype(np.float32)


def predire(modele, X, norm, batch=128):
    modele.eval()
    sorties = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            sorties.append(modele(torch.from_numpy(norm(X[i:i + batch]))).numpy())
    return np.concatenate(sorties)


def metriques(scores, vrai_idx):
    pred = scores.argmax(axis=1)
    top3 = np.argsort(-scores, axis=1)[:, :3]
    return pred, {
        "accuracy": float(accuracy_score(vrai_idx, pred)),
        "macro_f1": float(f1_score(vrai_idx, pred, average="macro")),
        "top3_accuracy": float(np.mean([vrai_idx[i] in top3[i] for i in range(len(vrai_idx))])),
    }


def entrainer(Xtr, ytr, Xva, yva, nb_classes, a, graine, verbeux=True, fabrique=None):
    """Entraîne un GRU (ou un autre modèle si fabrique(entree, nb_classes) est donné).
    Retourne (modele, normaliseur, historique)."""
    torch.manual_seed(graine)
    rng = np.random.default_rng(graine)
    norm = Normaliseur(Xtr)
    if fabrique is not None:
        modele = fabrique(Xtr.shape[2], nb_classes)
    else:
        modele = construire_modele(getattr(a, "architecture", "gru"), Xtr.shape[2], a.cachee, nb_classes, a.couches, a.dropout, a.bi)
    opt = torch.optim.Adam(modele.parameters(), lr=a.lr, weight_decay=1e-4)
    perte = nn.CrossEntropyLoss(label_smoothing=0.1)
    perte_val = nn.CrossEntropyLoss()

    meilleur, etat, sans_progres, hist = float("inf"), None, 0, []
    for ep in range(1, a.epoques + 1):
        modele.train()
        ordre = rng.permutation(len(Xtr))
        somme, bons = 0.0, 0
        for i in range(0, len(ordre), a.batch):
            b = ordre[i:i + a.batch]
            xb = np.stack([Xtr[j] if a.sans_aug else augmenter(Xtr[j], rng) for j in b])
            xb = torch.from_numpy(norm(xb))
            yb = torch.from_numpy(ytr[b])
            opt.zero_grad()
            sortie = modele(xb)
            l = perte(sortie, yb)
            l.backward()
            nn.utils.clip_grad_norm_(modele.parameters(), 5.0)
            opt.step()
            somme += l.item() * len(b)
            bons += int((sortie.argmax(dim=1) == yb).sum())
        pt, at = somme / len(Xtr), bons / len(Xtr)
        if len(Xva):
            sv = predire(modele, Xva, norm)
            pv = float(perte_val(torch.from_numpy(sv), torch.from_numpy(yva)))
            av = float(accuracy_score(yva, sv.argmax(axis=1)))
        else:
            pv, av = pt, float("nan")
        hist.append({"epoque": ep, "perte_train": pt, "acc_train": at, "perte_val": pv, "acc_val": av})
        if verbeux and (ep == 1 or ep % 5 == 0):
            print(f"  époque {ep:>3} | perte train {pt:.3f} (acc {at:.2f}) | perte val {pv:.3f} (acc {av:.3f})", flush=True)
        if pv < meilleur - 1e-4:
            meilleur, sans_progres = pv, 0
            etat = {k: v.clone() for k, v in modele.state_dict().items()}
        elif ep >= a.min_epoques:
            sans_progres += 1
            if sans_progres >= a.patience:
                if verbeux:
                    print(f"  arrêt anticipé à l'époque {ep} (la perte de validation ne baisse plus depuis {a.patience} époques)")
                break
    modele.load_state_dict(etat)
    return modele, norm, hist


def decouper_validation(idx, y_idx, rng, frac=0.15):
    """Met de côté environ 15 % des vidéos d'entraînement pour l'arrêt anticipé (au moins 1 vidéo
    d'entraînement par mot est conservée)."""
    par_mot = {}
    for i in idx:
        par_mot.setdefault(y_idx[i], []).append(i)
    tr, va = [], []
    for ids in par_mot.values():
        ids = list(rng.permutation(ids))
        nv = max(1, round(frac * len(ids))) if len(ids) >= 3 else 0
        va += ids[:nv]
        tr += ids[nv:]
    return tr, va


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dossier", default="WLASL")
    p.add_argument("--mots", type=int, default=30)
    p.add_argument("--min-videos", type=int, default=6)
    p.add_argument("--graine", type=int, default=0)
    p.add_argument("--keypoints", default="keypoints")
    p.add_argument("--remplir", action="store_true", help="remplir les images où une main n'est pas détectée")
    p.add_argument("--cv", type=int, default=0, help="validation croisée en K plis")
    p.add_argument("--epoques", type=int, default=150)
    p.add_argument("--min-epoques", type=int, default=40, help="pas d'arrêt anticipé avant cette époque")
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--cachee", type=int, default=64)
    p.add_argument("--couches", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--bi", action="store_true", help="GRU bidirectionnel")
    p.add_argument("--architecture", choices=["gru", "cnn1d", "transformer"], default="gru",
                   help="réseau à entraîner (cnn1d = meilleur sur nos comparaisons)")
    p.add_argument("--sans-aug", action="store_true", help="désactiver l'augmentation de données")
    a = p.parse_args()

    torch.set_num_threads(max(1, min(6, os.cpu_count() or 1)))
    racine = Path(a.dossier)
    lignes, mots = charger(racine, a.mots, a.min_videos, a.keypoints)
    if len(mots) < 3:
        print("Pas assez de mots pour entraîner. Lance d'abord extraire_keypoints.py.")
        return

    def seq(r):
        s = np.load(racine / a.keypoints / f"{r['video']}.npy")
        return remplir_manquants(s) if a.remplir else s

    X = np.stack([seq(r) for r in lignes]).astype(np.float32)
    y = np.array([r["mot"] for r in lignes])
    suffixe = "" if a.keypoints == "keypoints" else "_" + a.keypoints.replace("keypoints_", "")
    suffixe += "_remplir" if a.remplir else ""
    suffixe += "_sansaug" if a.sans_aug else ""
    suffixe += "_bi" if a.bi else ""
    suffixe += "" if a.architecture == "gru" else "_" + a.architecture

    # ---------------- validation croisée ----------------
    if a.cv:
        compte = Counter(y)
        ok = np.array([compte[m] >= a.cv for m in y])
        if not ok.all():
            print(f"{(~ok).sum()} vidéos retirées : mots avec moins de {a.cv} vidéos (nécessaire pour {a.cv} plis).")
            X, y = X[ok], y[ok]
        classes = sorted(set(y))
        y_idx = np.array([classes.index(m) for m in y])
        print(f"Validation croisée en {a.cv} plis sur {len(y)} vidéos, {len(classes)} mots.")
        rng = np.random.default_rng(a.graine)
        plis = []
        for k, (tr, te) in enumerate(StratifiedKFold(a.cv, shuffle=True, random_state=a.graine).split(X, y_idx), 1):
            print(f"Pli {k}/{a.cv} :")
            tr2, va = decouper_validation(tr, y_idx, rng)
            m, norm, _ = entrainer(X[tr2], y_idx[tr2], X[va], y_idx[va], len(classes), a, a.graine + k)
            _, met = metriques(predire(m, X[te], norm), y_idx[te])
            plis.append(met)
            print(f"  -> accuracy {met['accuracy']:.3f} | macro-F1 {met['macro_f1']:.3f} | top-3 {met['top3_accuracy']:.3f}")
        res = {"mots": len(classes), "videos": int(len(y)), "plis": a.cv, "hasard (1/N)": round(1 / len(classes), 4)}
        print("\n=== Résultat de la validation croisée (moyenne ± écart-type sur les plis) ===")
        for cle in ("accuracy", "macro_f1", "top3_accuracy"):
            v = np.array([m[cle] for m in plis])
            res[cle] = {"moyenne": round(float(v.mean()), 4), "ecart_type": round(float(v.std()), 4)}
            print(f"  {cle} : {v.mean():.3f} ± {v.std():.3f}")
        print(f"  hasard (1/N) : {res['hasard (1/N)']}")
        sortie = racine / f"resultats_gru_{len(classes)}mots{suffixe}_cv{a.cv}"
        sortie.mkdir(exist_ok=True)
        (sortie / "cv_resultats.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nFichier enregistré dans : {sortie}")
        return

    # ---------------- une seule répartition (identique à celle du SVM) ----------------
    train, val, test = repartir(lignes, a.graine)
    mots_train = set(y[train]) | set(y[val])
    test = [i for i in test if y[i] in mots_train]
    classes = sorted(set(y[train + val]))
    y_idx = np.array([classes.index(m) if m in classes else -1 for m in y])
    print(f"Train : {len(train)} | Validation : {len(val)} | Test : {len(test)} vidéos. {len(classes)} mots.")
    if not test:
        print("Aucune vidéo de test : vérifie la répartition.")
        return

    print(f"Entraînement du modèle {a.architecture} (CPU) ...")
    t0 = time.time()
    modele, norm, hist = entrainer(X[train], y_idx[train], X[val], y_idx[val], len(classes), a, a.graine)
    duree = time.time() - t0

    t1 = time.time()  # le modèle final est évalué une seule fois sur le test
    scores = predire(modele, X[test], norm)
    ms_par_pred = (time.time() - t1) / len(test) * 1000
    pred, met = metriques(scores, y_idx[test])
    resultats = {
        "mots": len(classes),
        "videos_train": len(train), "videos_val": len(val), "videos_test": len(test),
        "accuracy": round(met["accuracy"], 4),
        "macro_f1": round(met["macro_f1"], 4),
        "top3_accuracy": round(met["top3_accuracy"], 4),
        "hasard (1/N)": round(1 / len(classes), 4),
        "ms_par_prediction": round(ms_par_pred, 3),
        "duree_entrainement_s": round(duree, 1),
        "epoques": len(hist),
        "parametres": sum(p.numel() for p in modele.parameters()),
    }
    print("\n=== Résultats sur le test ===")
    for k, v in resultats.items():
        print(f"  {k} : {v}")

    sortie = racine / f"resultats_gru_{len(classes)}mots{suffixe}"
    sortie.mkdir(exist_ok=True)
    (sortie / "metrics.json").write_text(json.dumps(resultats, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save({"etat": modele.state_dict(), "classes": classes,
                "normalisation": {"lo": norm.lo, "hi": norm.hi, "mu": norm.mu, "sd": norm.sd},
                "config": {"architecture": a.architecture, "cachee": a.cachee, "couches": a.couches, "dropout": a.dropout, "bi": a.bi,
                           "remplir": a.remplir, "images": X.shape[1], "entree": X.shape[2]}},
               sortie / "modele_gru.pt")

    vrai = y_idx[test]
    cm = confusion_matrix(vrai, pred, labels=range(len(classes)))
    confusions = [(classes[i], classes[j], int(cm[i, j])) for i in range(len(classes)) for j in range(len(classes)) if i != j and cm[i, j] > 0]
    confusions.sort(key=lambda t: -t[2])
    with open(sortie / "confusions_frequentes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mot_reel", "mot_predit", "nombre"])
        w.writerows(confusions)
    print("Confusions les plus fréquentes :", confusions[:5])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ep = [h["epoque"] for h in hist]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        ax[0].plot(ep, [h["perte_train"] for h in hist], label="train")
        ax[0].plot(ep, [h["perte_val"] for h in hist], label="validation")
        ax[0].set_title("Perte")
        ax[0].set_xlabel("Époque")
        ax[0].legend()
        ax[1].plot(ep, [h["acc_train"] for h in hist], label="train")
        ax[1].plot(ep, [h["acc_val"] for h in hist], label="validation")
        ax[1].set_title("Accuracy")
        ax[1].set_xlabel("Époque")
        ax[1].legend()
        fig.tight_layout()
        fig.savefig(sortie / "courbe_apprentissage.png", dpi=130)
        if len(classes) <= 40:
            fig, ax = plt.subplots(figsize=(10, 9))
            ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
            ax.set_yticks(range(len(classes)), classes, fontsize=7)
            ax.set_xlabel("Prédit")
            ax.set_ylabel("Réel")
            ax.set_title("Matrice de confusion (test)")
            fig.tight_layout()
            fig.savefig(sortie / "confusion_matrix.png", dpi=130)
    except ImportError:
        print("matplotlib absent : pas de figures (python -m pip install matplotlib).")
    print(f"\nFichiers enregistrés dans : {sortie}")


if __name__ == "__main__":
    main()