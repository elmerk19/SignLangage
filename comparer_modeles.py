"""Compare plusieurs modèles sur exactement les mêmes vidéos (même répartition, mêmes métriques).

Modèles : svm, rf (forêt aléatoire), xgboost (optionnel), gru, cnn1d, transformer.
Installation : python -m pip install torch scikit-learn numpy matplotlib      (xgboost : facultatif)

Exemples :
    python comparer_modeles.py --mots 30 --min-videos 8 --remplir
    python comparer_modeles.py --mots 100 --min-videos 6 --remplir --modeles svm,gru,cnn1d
    python comparer_modeles.py --mots 30 --min-videos 8 --remplir --repetitions 3      # moyenne ± écart-type
    python comparer_modeles.py --remplir --courbe 30:8,100:6,300:4 --modeles svm,gru   # précision selon le nb de mots

Protocole (le même pour tous) :
- Répartition train / validation / test fixée par --graine (celle de entrainer_svm.repartir).
- svm et rf : calculés sur 1488 caractéristiques par vidéo, entraînés sur le train.
- gru, cnn1d, transformer : entraînés sur le train, la validation sert à l'arrêt anticipé, mêmes réglages.
- Le test n'est utilisé qu'une seule fois, à la fin.
- ms_par_prediction : temps du modèle (plus le calcul des caractéristiques pour svm/rf/xgboost),
  sans MediaPipe, sur CPU.
Les fichiers entrainer_svm.py et entrainer_gru.py doivent être dans le même dossier.

Sortie : WLASL/resultats_comparaison_<N>mots[_remplir]/comparaison.csv, comparaison.json, comparaison.png
         Avec --courbe : WLASL/resultats_courbe_vocabulaire/courbe.csv et courbe.png
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from torch import nn

from entrainer_gru import ModeleGRU, entrainer, metriques, predire
from entrainer_svm import caracteristiques, charger, creer_modele, remplir_manquants, repartir

TOUS = ["svm", "rf", "xgboost", "gru", "cnn1d", "transformer"]
PAR_DEFAUT = ["svm", "rf", "gru", "cnn1d", "transformer"]


# ----------------------------------------------------------------------------
# Deux modèles neuronaux de plus (même entrée que le GRU : séquences 32 x 149)
# ----------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------
# Outils
# ----------------------------------------------------------------------------
def completer(scores, classes_presentes, K):
    """Remet les scores d'un modèle sklearn dans un tableau (n, K) même si une classe manquait au train."""
    classes_presentes = np.asarray(classes_presentes, dtype=int)
    if len(classes_presentes) == K:
        return scores
    sortie = np.full((len(scores), K), scores.min() - 1.0, dtype=np.float64)
    sortie[:, classes_presentes] = scores
    return sortie


def preparer(racine, nb_mots, min_videos, kp, remplir):
    lignes, mots = charger(racine, nb_mots, min_videos, kp)
    if len(mots) < 3:
        raise SystemExit("Pas assez de mots. Lance d'abord extraire_keypoints.py.")

    def seq(r):
        s = np.load(racine / kp / f"{r['video']}.npy")
        return remplir_manquants(s) if remplir else s

    X = np.stack([seq(r) for r in lignes]).astype(np.float32)
    y = np.array([r["mot"] for r in lignes])
    return lignes, X, y


def lancer(nom, ctx):
    """Entraîne le modèle `nom` et retourne (scores_test, nb_parametres, duree_train_s, ms_par_prediction)."""
    a, K, g = ctx.a, ctx.K, ctx.graine
    Xtr, ytr, Xva, yva, Xte = ctx.X[ctx.train], ctx.yi[ctx.train], ctx.X[ctx.val], ctx.yi[ctx.val], ctx.X[ctx.test]
    t0 = time.time()
    if nom in ("svm", "rf", "xgboost"):
        Ftr = np.stack([caracteristiques(s) for s in Xtr])
        t1 = time.time()
        Fte = np.stack([caracteristiques(s) for s in Xte])
        ms_carac = (time.time() - t1) / len(Xte) * 1000
        if nom == "svm":
            m = creer_modele(a.C).fit(Ftr, ytr)
        elif nom == "rf":
            m = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=g).fit(Ftr, ytr)
        else:
            from xgboost import XGBClassifier

            classes = np.unique(ytr)
            m = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, subsample=0.8,
                              colsample_bytree=0.5, n_jobs=os.cpu_count() or 1, random_state=g)
            m.fit(Ftr, np.searchsorted(classes, ytr))
        duree = time.time() - t0
        t1 = time.time()
        if nom == "svm":
            brut = m.decision_function(Fte)
            classes_ = m.classes_
        else:
            brut = m.predict_proba(Fte)
            classes_ = np.unique(ytr) if nom == "xgboost" else m.classes_
        ms = (time.time() - t1) / len(Xte) * 1000 + ms_carac
        return completer(brut, classes_, K), None, duree, ms

    fabriques = {
        "gru": None,
        "cnn1d": lambda e, k: ModeleCNN1D(e, a.cachee, k, a.dropout),
        "transformer": lambda e, k: ModeleTransformer(e, a.cachee, k, a.dropout),
    }
    modele, norm, hist = entrainer(Xtr, ytr, Xva, yva, K, a, g, verbeux=a.verbeux, fabrique=fabriques[nom])
    duree = time.time() - t0
    t1 = time.time()
    scores = predire(modele, Xte, norm)
    ms = (time.time() - t1) / len(Xte) * 1000
    return scores, sum(p.numel() for p in modele.parameters()), duree, ms


def comparer(racine, nb_mots, min_videos, modeles, a):
    """Retourne {modele: [métriques par répétition]} et le nombre de mots réellement utilisés."""
    lignes, X, y = preparer(racine, nb_mots, min_videos, a.keypoints, a.remplir)
    resultats = {m: [] for m in modeles}
    K_final = None
    for rep in range(a.repetitions):
        graine = a.graine + rep
        train, val, test = repartir(lignes, graine)
        mots_train = set(y[train]) | set(y[val])
        test = [i for i in test if y[i] in mots_train]
        classes = sorted(mots_train)
        yi = np.array([classes.index(m) if m in classes else -1 for m in y])
        K_final = len(classes)
        print(f"\n--- Répétition {rep + 1}/{a.repetitions} (graine {graine}) : "
              f"train {len(train)}, val {len(val)}, test {len(test)}, {K_final} mots ---")
        ctx = SimpleNamespace(X=X, yi=yi, train=train, val=val, test=test, K=K_final, a=a, graine=graine)
        for nom in modeles:
            print(f"* {nom} ...", flush=True)
            scores, params, duree, ms = lancer(nom, ctx)
            _, met = metriques(scores, yi[test])
            met.update({"duree_entrainement_s": round(duree, 1), "ms_par_prediction": round(ms, 3), "parametres": params,
                        "videos_test": len(test)})
            resultats[nom].append(met)
            print(f"    accuracy {met['accuracy']:.3f} | macro-F1 {met['macro_f1']:.3f} | top-3 {met['top3_accuracy']:.3f} "
                  f"| {met['duree_entrainement_s']} s | {met['ms_par_prediction']} ms/prédiction", flush=True)
    return resultats, K_final


def resume(resultats):
    lignes = []
    for nom, liste in resultats.items():
        ligne = {"modele": nom}
        for cle in ("accuracy", "macro_f1", "top3_accuracy"):
            v = np.array([m[cle] for m in liste])
            ligne[cle] = round(float(v.mean()), 4)
            ligne[cle + "_ecart_type"] = round(float(v.std()), 4) if len(v) > 1 else ""
        ligne["ms_par_prediction"] = round(float(np.mean([m["ms_par_prediction"] for m in liste])), 3)
        ligne["duree_entrainement_s"] = round(float(np.mean([m["duree_entrainement_s"] for m in liste])), 1)
        ligne["parametres"] = liste[0]["parametres"] if liste[0]["parametres"] is not None else ""
        lignes.append(ligne)
    return lignes


def afficher(lignes, K, reps):
    print(f"\n=== Comparaison ({K} mots, hasard = {1 / K:.3f}, {reps} répétition(s)) ===")
    print(f"{'modèle':<13}{'accuracy':>10}{'macro-F1':>10}{'top-3':>8}{'ms/préd.':>10}{'train (s)':>11}")
    for l in sorted(lignes, key=lambda r: -r["accuracy"]):
        et = f" ± {l['accuracy_ecart_type']:.3f}" if l["accuracy_ecart_type"] != "" else ""
        print(f"{l['modele']:<13}{l['accuracy']:>10.3f}{l['macro_f1']:>10.3f}{l['top3_accuracy']:>8.3f}"
              f"{l['ms_par_prediction']:>10.2f}{l['duree_entrainement_s']:>11.1f}{et}")


def ecrire_csv(chemin, lignes):
    with open(chemin, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0].keys()))
        w.writeheader()
        w.writerows(lignes)


def graphique(chemin, lignes, K):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib absent : pas de figure.")
        return
    lignes = sorted(lignes, key=lambda r: -r["accuracy"])
    noms = [l["modele"] for l in lignes]
    x = np.arange(len(noms))
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, (cle, lab, col) in enumerate([("accuracy", "accuracy", "#2563eb"), ("macro_f1", "macro-F1", "#7c3aed"),
                                         ("top3_accuracy", "top-3", "#16a34a")]):
        vals = [l[cle] for l in lignes]
        err = [l[cle + "_ecart_type"] if l[cle + "_ecart_type"] != "" else 0 for l in lignes]
        ax.bar(x + (k - 1) * 0.26, vals, 0.26, yerr=err, label=lab, color=col, capsize=3)
    ax.axhline(1 / K, color="#64748b", ls="--", lw=1)
    ax.text(len(noms) - 0.5, 1 / K, " hasard", va="bottom", ha="right", fontsize=8, color="#64748b")
    ax.set_xticks(x)
    ax.set_xticklabels(noms)
    ax.set_ylim(0, 1)
    ax.set_title(f"Comparaison des modèles ({K} mots, mêmes vidéos de test)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dossier", default="WLASL")
    p.add_argument("--mots", type=int, default=30)
    p.add_argument("--min-videos", type=int, default=6)
    p.add_argument("--graine", type=int, default=0)
    p.add_argument("--repetitions", type=int, default=1, help="répète avec des graines différentes (moyenne ± écart-type)")
    p.add_argument("--keypoints", default="keypoints")
    p.add_argument("--remplir", action="store_true")
    p.add_argument("--modeles", default=",".join(PAR_DEFAUT), help="liste parmi : " + ",".join(TOUS))
    p.add_argument("--courbe", default="", help="ex. 30:8,100:6,300:4  (mots:min-videos) : précision selon le nombre de mots")
    p.add_argument("--C", type=float, default=10.0, help="paramètre C du SVM")
    p.add_argument("--epoques", type=int, default=150)
    p.add_argument("--min-epoques", type=int, default=40)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--cachee", type=int, default=64)
    p.add_argument("--couches", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--verbeux", action="store_true", help="afficher les époques d'entraînement")
    a = p.parse_args()
    a.bi, a.sans_aug = False, False  # réglages du GRU de base
    modeles = [m.strip() for m in a.modeles.split(",") if m.strip()]
    for m in modeles:
        if m not in TOUS:
            raise SystemExit(f"Modèle inconnu : {m}. Choix : {', '.join(TOUS)}")
    if "xgboost" in modeles:
        try:
            import xgboost  # noqa: F401
        except ImportError:
            raise SystemExit("xgboost n'est pas installé : python -m pip install xgboost (ou retire-le de --modeles).")
    torch.set_num_threads(max(1, min(6, os.cpu_count() or 1)))
    racine = Path(a.dossier)
    suffixe = "_remplir" if a.remplir else ""

    if a.courbe:
        points = []
        for morceau in a.courbe.split(","):
            n, mv = morceau.split(":")
            points.append((int(n), int(mv)))
        lignes_courbe = []
        for n, mv in points:
            print(f"\n################ {n} mots (au moins {mv} vidéos par mot) ################")
            res, K = comparer(racine, n, mv, modeles, a)
            for l in resume(res):
                lignes_courbe.append({"mots_demandes": n, "mots_reels": K, "min_videos": mv, "hasard": round(1 / K, 4), **l})
        sortie = racine / "resultats_courbe_vocabulaire"
        sortie.mkdir(exist_ok=True)
        ecrire_csv(sortie / "courbe.csv", lignes_courbe)
        print("\n=== Précision selon le nombre de mots ===")
        for l in lignes_courbe:
            print(f"  {l['mots_reels']:>4} mots | {l['modele']:<12} accuracy {l['accuracy']:.3f} | top-3 {l['top3_accuracy']:.3f} | hasard {l['hasard']:.4f}")
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(7, 4))
            for m in modeles:
                pts = sorted((l["mots_reels"], l["accuracy"]) for l in lignes_courbe if l["modele"] == m)
                ax.plot([q[0] for q in pts], [q[1] for q in pts], marker="o", label=m)
            ks = sorted({l["mots_reels"] for l in lignes_courbe})
            ax.plot(ks, [1 / k for k in ks], "--", color="#64748b", label="hasard (1/N)")
            ax.set_xscale("log")
            ax.set_xticks(ks)
            ax.set_xticklabels([str(k) for k in ks])
            ax.set_xlabel("Nombre de mots")
            ax.set_ylabel("Accuracy (test)")
            ax.set_ylim(0, 1)
            ax.set_title("Précision selon la taille du vocabulaire")
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(sortie / "courbe.png", dpi=150)
        except ImportError:
            print("matplotlib absent : pas de figure.")
        print(f"\nFichiers enregistrés dans : {sortie}")
        return

    res, K = comparer(racine, a.mots, a.min_videos, modeles, a)
    lignes = resume(res)
    afficher(lignes, K, a.repetitions)
    sortie = racine / f"resultats_comparaison_{K}mots{suffixe}"
    sortie.mkdir(exist_ok=True)
    ecrire_csv(sortie / "comparaison.csv", lignes)
    (sortie / "comparaison.json").write_text(json.dumps({"mots": K, "hasard": round(1 / K, 4), "repetitions": a.repetitions,
                                                         "details": res, "resume": lignes}, indent=2, ensure_ascii=False, default=str),
                                             encoding="utf-8")
    graphique(sortie / "comparaison.png", lignes, K)
    print(f"\nFichiers enregistrés dans : {sortie}")


if __name__ == "__main__":
    main()
