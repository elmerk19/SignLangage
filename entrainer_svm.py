"""Modèle de référence : SVM sur les points clés.

Installation : python -m pip install scikit-learn numpy matplotlib joblib
Exemples :
    python entrainer_svm.py --mots 30 --min-videos 8              # une répartition 70/15/15
    python entrainer_svm.py --mots 100 --min-videos 6 --cv 5      # validation croisée en 5 plis
    python entrainer_svm.py --mots 100 --min-videos 6 --remplir   # remplit les mains non détectées

Entrée : WLASL/labels.csv et WLASL/keypoints/*.npy (créés par extraire_keypoints.py)
Sortie : WLASL/resultats_svm_<N>mots/ avec metrics.json, modele.joblib,
         confusions_frequentes.csv et confusion_matrix.png (si <= 40 mots)
         Avec --cv : WLASL/resultats_svm_<N>mots_cv<K>/cv_resultats.json

Répartition train / validation / test (sans --cv) :
  - si les étiquettes (tags) de labels.csv contiennent train / val / test, elles sont utilisées ;
  - sinon, répartition stratifiée par mot (environ 70 % / 15 % / 15 %).
Les fonctions charger, repartir et remplir_manquants sont réutilisées par entrainer_gru.py,
ce qui garantit que le SVM et le GRU sont comparés sur les mêmes données.
"""
import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# --------------------------------------------------------------------------
# Données (réutilisées par entrainer_gru.py)
# --------------------------------------------------------------------------
def remplir_manquants(seq: np.ndarray) -> np.ndarray:
    """Quand une main n'est pas détectée sur une image, on recopie sa position connue la plus proche
    dans le temps. Les deux indicateurs de présence (2 dernières valeurs) ne sont pas modifiés."""
    s = seq.copy()
    for debut, drapeau in ((0, -2), (63, -1)):  # main gauche, main droite
        vu = s[:, drapeau] > 0.5
        if not vu.any() or vu.all():
            continue
        idx_vus = np.flatnonzero(vu)
        for t in np.flatnonzero(~vu):
            proche = idx_vus[np.abs(idx_vus - t).argmin()]
            s[t, debut:debut + 63] = s[proche, debut:debut + 63]
    return s


def caracteristiques(seq: np.ndarray, segments: int = 8) -> np.ndarray:
    """Transforme une séquence (32, 149) en un vecteur fixe : position moyenne par segment de temps,
    variation globale et vitesse moyenne. Les segments gardent une trace de l'ordre du mouvement."""
    morceaux = np.array_split(seq, segments)
    moy = np.concatenate([m.mean(axis=0) for m in morceaux])
    ecart = seq.std(axis=0)
    vitesse = np.abs(np.diff(seq[:, :-2], axis=0)).mean(axis=0)
    return np.concatenate([moy, ecart, vitesse]).astype(np.float32)


def charger(racine: Path, nb_mots: int, min_videos: int, dossier_kp: str = "keypoints"):
    """nb_mots <= 0 : tous les mots qui ont au moins min_videos exemples (WLASL ~2000)."""
    with open(racine / "labels.csv", encoding="utf-8") as f:
        lignes = [r for r in csv.DictReader(f) if (racine / dossier_kp / f"{r['video']}.npy").exists()]
    compte = Counter(r["mot"] for r in lignes)
    mots = [m for m, n in compte.most_common() if n >= min_videos]
    if nb_mots > 0:
        mots = mots[:nb_mots]
    garde = set(mots)
    lignes = [r for r in lignes if r["mot"] in garde]
    print(f"{len(lignes)} vidéos avec points clés, {len(mots)} mots retenus (>= {min_videos} vidéos chacun).")
    if nb_mots > 0 and len(mots) < nb_mots:
        print(f"Attention : seulement {len(mots)} mots disponibles sur les {nb_mots} demandés.")
    return lignes, mots


def repartir(lignes, graine: int):
    """Retourne les listes d'indices (train, val, test)."""
    tags = [{t.lower() for t in r["tags"].split("|") if t} & {"train", "val", "test"} for r in lignes]
    if all(len(t) == 1 for t in tags):
        print("Répartition train/val/test lue dans les étiquettes du dataset.")
        idx = {"train": [], "val": [], "test": []}
        for i, t in enumerate(tags):
            idx[next(iter(t))].append(i)
        return idx["train"], idx["val"], idx["test"]
    print("Répartition stratifiée par mot (70 % / 15 % / 15 %).")
    rng = np.random.default_rng(graine)
    par_mot = defaultdict(list)
    for i, r in enumerate(lignes):
        par_mot[r["mot"]].append(i)
    train, val, test = [], [], []
    for mot, ids in par_mot.items():
        ids = list(rng.permutation(ids))
        n = len(ids)
        nt = max(1, round(0.15 * n))
        nv = max(1, round(0.15 * n)) if n >= 4 else 0
        test += ids[:nt]
        val += ids[nt:nt + nv]
        train += ids[nt + nv:]
    return train, val, test


# --------------------------------------------------------------------------
# Modèle et métriques
# --------------------------------------------------------------------------
def creer_modele(c: float):
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=c, gamma="scale", decision_function_shape="ovr"))


def evaluer(modele, X, vrai):
    scores = modele.decision_function(X)
    pred = modele.classes_[scores.argmax(axis=1)]
    top3_idx = np.argsort(-scores, axis=1)[:, :3]
    top3 = np.mean([vrai[i] in set(modele.classes_[top3_idx[i]]) for i in range(len(vrai))])
    return pred, {
        "accuracy": float(accuracy_score(vrai, pred)),
        "macro_f1": float(f1_score(vrai, pred, average="macro")),
        "top3_accuracy": float(top3),
    }


def validation_croisee(X, y, k: int, c: float, graine: int):
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=graine)
    plis = []
    for i, (tr, te) in enumerate(skf.split(X, y), 1):
        m = creer_modele(c).fit(X[tr], y[tr])
        _, met = evaluer(m, X[te], y[te])
        plis.append(met)
        print(f"  pli {i}/{k} : accuracy {met['accuracy']:.3f} | macro-F1 {met['macro_f1']:.3f} | top-3 {met['top3_accuracy']:.3f}")
    return plis


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dossier", default="WLASL")
    p.add_argument("--mots", type=int, default=30, help="nombre de mots (les plus fréquents)")
    p.add_argument("--min-videos", type=int, default=6)
    p.add_argument("--graine", type=int, default=0)
    p.add_argument("--keypoints", default="keypoints",
                   help="dossier des points clés (keypoints, ou keypoints_suivi pour l'expérience de suivi)")
    p.add_argument("--cv", type=int, default=0, help="validation croisée en K plis (ex. 5) au lieu d'une seule répartition")
    p.add_argument("--C", type=float, default=0, help="paramètre C du SVM (0 = choisi sur la validation, ou 10 avec --cv)")
    p.add_argument("--remplir", action="store_true", help="remplir les images où une main n'est pas détectée")
    a = p.parse_args()

    racine = Path(a.dossier)
    lignes, mots = charger(racine, a.mots, a.min_videos, a.keypoints)
    if len(mots) < 3:
        print("Pas assez de mots pour entraîner. Lance d'abord extraire_keypoints.py.")
        return

    def seq(r):
        s = np.load(racine / a.keypoints / f"{r['video']}.npy")
        return remplir_manquants(s) if a.remplir else s

    X = np.stack([caracteristiques(seq(r)) for r in lignes])
    y = np.array([r["mot"] for r in lignes])
    print(f"Matrice de caractéristiques : {X.shape[0]} vidéos x {X.shape[1]} valeurs."
          + (" (mains manquantes remplies)" if a.remplir else ""))
    suffixe = "" if a.keypoints == "keypoints" else "_" + a.keypoints.replace("keypoints_", "")
    suffixe += "_remplir" if a.remplir else ""

    # ---------------- validation croisée ----------------
    if a.cv:
        compte = Counter(y)
        ok = np.array([compte[m] >= a.cv for m in y])
        if not ok.all():
            print(f"{(~ok).sum()} vidéos retirées : mots avec moins de {a.cv} vidéos (nécessaire pour {a.cv} plis).")
            X, y = X[ok], y[ok]
        c = a.C or 10
        print(f"Validation croisée en {a.cv} plis (C = {c}) sur {len(y)} vidéos, {len(set(y))} mots :")
        plis = validation_croisee(X, y, a.cv, c, a.graine)
        res = {"mots": len(set(y)), "videos": int(len(y)), "plis": a.cv, "C": c, "hasard (1/N)": round(1 / len(set(y)), 4)}
        print("\n=== Résultat de la validation croisée (moyenne ± écart-type sur les plis) ===")
        for cle in ("accuracy", "macro_f1", "top3_accuracy"):
            v = np.array([m[cle] for m in plis])
            res[cle] = {"moyenne": round(float(v.mean()), 4), "ecart_type": round(float(v.std()), 4)}
            print(f"  {cle} : {v.mean():.3f} ± {v.std():.3f}")
        print(f"  hasard (1/N) : {res['hasard (1/N)']}")
        sortie = racine / f"resultats_svm_{len(set(y))}mots{suffixe}_cv{a.cv}"
        sortie.mkdir(exist_ok=True)
        (sortie / "cv_resultats.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nFichier enregistré dans : {sortie}")
        return

    # ---------------- une seule répartition ----------------
    train, val, test = repartir(lignes, a.graine)
    mots_train = set(y[train]) | set(y[val])  # on retire des tests les mots absents de l'entraînement
    test = [i for i in test if y[i] in mots_train]
    print(f"Train : {len(train)} | Validation : {len(val)} | Test : {len(test)} vidéos.")
    if not test:
        print("Aucune vidéo de test : vérifie la répartition.")
        return

    meilleur_c, meilleure_acc = a.C or 10, -1.0
    if val and not a.C:
        for c in (1, 10, 100):
            m = creer_modele(c).fit(X[train], y[train])
            acc = accuracy_score(y[val], m.predict(X[val]))
            print(f"  C = {c:>3} -> accuracy validation : {acc:.3f}")
            if acc > meilleure_acc:
                meilleur_c, meilleure_acc = c, acc
    print(f"C retenu : {meilleur_c}")

    apprentissage = train + val  # modèle final : train + validation
    final = creer_modele(meilleur_c).fit(X[apprentissage], y[apprentissage])

    t0 = time.time()
    pred, met = evaluer(final, X[test], y[test])
    ms_par_pred = (time.time() - t0) / len(test) * 1000
    vrai = y[test]

    resultats = {
        "mots": len(mots),
        "videos_train": len(train), "videos_val": len(val), "videos_test": len(test),
        "C": meilleur_c,
        "accuracy": round(met["accuracy"], 4),
        "macro_f1": round(met["macro_f1"], 4),
        "top3_accuracy": round(met["top3_accuracy"], 4),
        "hasard (1/N)": round(1 / len(mots), 4),
        "ms_par_prediction": round(ms_par_pred, 3),
    }
    print("\n=== Résultats sur le test ===")
    for k, v in resultats.items():
        print(f"  {k} : {v}")

    sortie = racine / f"resultats_svm_{len(mots)}mots{suffixe}"
    sortie.mkdir(exist_ok=True)
    (sortie / "metrics.json").write_text(json.dumps(resultats, indent=2, ensure_ascii=False), encoding="utf-8")
    joblib.dump({"modele": final, "classes": [str(c) for c in final.classes_], "segments": 8}, sortie / "modele.joblib")

    classes = [str(c) for c in final.classes_]
    cm = confusion_matrix(vrai, pred, labels=final.classes_)
    confusions = [(classes[i], classes[j], int(cm[i, j])) for i in range(len(classes)) for j in range(len(classes)) if i != j and cm[i, j] > 0]
    confusions.sort(key=lambda t: -t[2])
    with open(sortie / "confusions_frequentes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mot_reel", "mot_predit", "nombre"])
        w.writerows(confusions)
    print("Confusions les plus fréquentes :", confusions[:5])

    if len(classes) <= 40:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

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
            print("matplotlib absent : pas de figure (python -m pip install matplotlib).")
    print(f"\nFichiers enregistrés dans : {sortie}")


if __name__ == "__main__":
    main()
