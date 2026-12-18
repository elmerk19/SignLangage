"""Améliorer la précision sans tricher : choisir les mots les plus reconnaissables + ensemble de réseaux.

Idée : la précision baisse quand le nombre de mots augmente. Ce script mesure, honnêtement, la précision
pour plusieurs tailles de vocabulaire (10, 15, 20, 30, 50 mots) et la compare avec un ensemble de réseaux.

Protocole (le test n'est JAMAIS utilisé pour choisir les mots) :
  1. On part d'un lot de mots (--mots 100 --min-videos 6) et de la répartition train / val / test de entrainer_svm.py.
  2. Sur train + val seulement, une validation croisée donne, pour chaque mot, un score F1 « hors pli ».
  3. On garde les N mots au meilleur score F1 (N = 10, 15, 20, 30, 50).
  4. Pour chaque N, on entraîne --graines réseaux (graines différentes) sur ces mots : on compare
     un seul réseau (moyenne ± écart-type) et l'ensemble (moyenne des probabilités), sur le test.
  5. On enregistre le modèle de --n-final mots (modele_gru.pt, utilisable par l'API, reconnaissance.py et calibrer_rejet.py).

Option --pretrain (utiliser TOUTES les vidéos, ex. 11 800) :
  avant l'étape 4, le réseau est pré-entraîné sur toutes les vidéos de train + val de tous les mots (~2000), puis ajusté
  (fine-tuning) sur les N mots choisis. Les vidéos de test ne sont jamais utilisées pour le pré-entraînement.
  Avec --comparer-sans-pretrain, on mesure aussi les réseaux entraînés de zéro, pour savoir si le pré-entraînement aide.

Exemples :
    python ameliorer_precision.py --mots 100 --min-videos 6 --remplir --architecture cnn1d
    python ameliorer_precision.py --tailles 10 20 30 --graines 3 --plis 3 --n-final 20
    python ameliorer_precision.py --pretrain --comparer-sans-pretrain --remplir     # utilise toutes les vidéos
    python ameliorer_precision.py --test-rapide          # petit essai pour vérifier que tout marche

Sorties : WLASL/resultats_precision/  precision_vs_mots.csv, mots_N<k>.txt, mots_classes.csv, modele_gru.pt, resume.json
Attention : un vocabulaire réduit à des mots « faciles » donne un meilleur chiffre, mais le site reconnaît alors
moins de mots. Dans le rapport, il faut dire les deux choses : la précision ET le nombre de mots.
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from entrainer_gru import decouper_validation, entrainer, metriques, predire
from entrainer_svm import charger, remplir_manquants, repartir


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def reglages(a, epoques=None, lr=None, batch=None):
    """Objet d'options attendu par entrainer()."""
    return argparse.Namespace(
        architecture=a.architecture, cachee=a.cachee, couches=1, dropout=a.dropout, bi=False,
        lr=lr or a.lr, batch=batch or a.batch, epoques=epoques or a.epoques, min_epoques=min(a.min_epoques, epoques or a.epoques),
        patience=a.patience, sans_aug=False, mixup=a.mixup, equilibre=False, poids_classes=True)


def classer_mots(X, y, train, val, a):
    """Score F1 de chaque mot en validation croisée sur train + val (le test n'est pas touché)."""
    dev = np.array(train + val)
    mots = sorted(set(y[dev]))
    compte = {m: int((y[dev] == m).sum()) for m in mots}
    plis = min(a.plis, min(compte.values()))
    if plis < 2:
        raise SystemExit("Pas assez de vidéos par mot pour la validation croisée (il faut au moins 2 vidéos d'entraînement par mot).")
    if plis < a.plis:
        print(f"Validation croisée réduite à {plis} plis (un mot n'a que {min(compte.values())} vidéos d'entraînement).")
    idx = {m: i for i, m in enumerate(mots)}
    yd = np.array([idx[m] for m in y[dev]])
    oof = np.full(len(dev), -1)
    rng = np.random.default_rng(a.graine)
    o = reglages(a, a.epoques_selection)
    for k, (tr, te) in enumerate(StratifiedKFold(plis, shuffle=True, random_state=a.graine).split(dev, yd), 1):
        print(f"  sélection des mots, pli {k}/{plis} ...", flush=True)
        tr2, va = decouper_validation(tr, yd, rng)
        m, norm, _ = entrainer(X[dev[tr2]], yd[tr2], X[dev[va]], yd[va], len(mots), o, a.graine + k, verbeux=False)
        oof[te] = predire(m, X[dev[te]], norm).argmax(axis=1)
    f1 = f1_score(yd, oof, labels=range(len(mots)), average=None, zero_division=0)
    rappel = np.array([(oof[yd == i] == i).mean() for i in range(len(mots))])
    classement = sorted(range(len(mots)), key=lambda i: (-f1[i], -rappel[i], mots[i]))
    return [(mots[i], float(f1[i]), float(rappel[i]), compte[mots[i]]) for i in classement]


def pretrainer(X, y, train, val, a, chemin):
    """Pré-entraîne le réseau sur tous les mots (train + val seulement). Retourne les poids sans la dernière couche."""
    from entrainer_gru import construire_modele
    if chemin.exists() and not a.refaire_pretrain:
        print(f"  pré-entraînement déjà fait : {chemin} (--refaire-pretrain pour le refaire)")
        return torch.load(chemin, map_location="cpu", weights_only=False)["corps"]
    classes = sorted(set(y[train]))
    idx = {m: i for i, m in enumerate(classes)}
    tr = list(train)
    va = [i for i in val if y[i] in idx]
    yi = np.array([idx.get(m, -1) for m in y])
    print(f"  pré-entraînement : {len(tr)} vidéos train, {len(va)} val, {len(classes)} mots (le test n'est pas utilisé)")
    o = reglages(a, a.epoques_pretrain, a.lr, a.batch_pretrain)
    o.min_epoques = min(a.min_epoques, a.epoques_pretrain)
    t0 = time.time()
    m, _, _ = entrainer(X[tr], yi[tr], X[va], yi[va], len(classes), o, a.graine, verbeux=True)
    print(f"  pré-entraînement terminé en {time.time() - t0:.0f} s")
    corps = {k: v.clone() for k, v in m.state_dict().items() if not k.startswith("sortie.")}
    torch.save({"corps": corps, "classes": classes}, chemin)
    return corps


def fabrique_depuis(corps, a):
    """Fabrique de réseaux dont le corps est pré-entraîné ; seule la dernière couche (sortie) est neuve."""
    from entrainer_gru import construire_modele

    def fab(entree, nb_classes):
        m = construire_modele(a.architecture, entree, a.cachee, nb_classes, 1, a.dropout, False)
        manque = m.load_state_dict(corps, strict=False)
        assert all(k.startswith("sortie.") for k in manque.missing_keys), manque
        return m
    return fab


def ensemble_sur(mots, X, y, train, val, test, a, sortie_modele=None, fabrique=None, lr=None, etiquette=""):
    """Entraîne a.graines réseaux sur ces mots. Retourne un dictionnaire de résultats (+ sauvegarde éventuelle)."""
    classes = sorted(mots)
    idx = {m: i for i, m in enumerate(classes)}
    garde = lambda ids: [i for i in ids if y[i] in idx]
    tr, va, te = garde(train), garde(val), garde(test)
    yi = np.array([idx.get(m, -1) for m in y])
    if not te:
        return None
    o = reglages(a, lr=lr)
    modeles, probas, simples = [], [], []
    norm = None
    for s in range(a.graines):
        m, norm, hist = entrainer(X[tr], yi[tr], X[va], yi[va], len(classes), o, a.graine + 100 * s, verbeux=False,
                                  fabrique=fabrique)
        sc = predire(m, X[te], norm)
        _, met = metriques(sc, yi[te])
        simples.append(met)
        probas.append(softmax(sc))
        modeles.append(m)
        print(f"    {etiquette}réseau {s + 1}/{a.graines} : accuracy {met['accuracy']:.3f}", flush=True)
    moy = np.mean(probas, axis=0)
    _, met_e = metriques(np.log(moy + 1e-9), yi[te])
    acc = np.array([m["accuracy"] for m in simples])
    res = {
        "mots": len(classes), "videos_train": len(tr), "videos_val": len(va), "videos_test": len(te),
        "hasard": round(1 / len(classes), 4),
        "seul_accuracy_moy": round(float(acc.mean()), 4), "seul_accuracy_ecart": round(float(acc.std()), 4),
        "seul_top3_moy": round(float(np.mean([m["top3_accuracy"] for m in simples])), 4),
        "seul_f1_moy": round(float(np.mean([m["macro_f1"] for m in simples])), 4),
        "ensemble_accuracy": round(met_e["accuracy"], 4), "ensemble_top3": round(met_e["top3_accuracy"], 4),
        "ensemble_f1": round(met_e["macro_f1"], 4), "reseaux": a.graines,
    }
    if sortie_modele is not None:
        paquet = {"etats": [{k: v.clone() for k, v in m.state_dict().items()} for m in modeles],
                  "etat": modeles[0].state_dict(), "classes": classes,
                  "normalisation": {"lo": norm.lo, "hi": norm.hi, "mu": norm.mu, "sd": norm.sd},
                  "config": {"architecture": a.architecture, "cachee": a.cachee, "couches": 1, "dropout": a.dropout, "bi": False,
                             "remplir": a.remplir, "images": X.shape[1], "entree": X.shape[2], "reseaux": a.graines,
                             "lot_mots": 0 if a.pretrain else a.mots, "lot_min_videos": 1 if a.pretrain else a.min_videos,
                             "pretrain": bool(fabrique)}}
        torch.save(paquet, sortie_modele)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dossier", default="WLASL")
    p.add_argument("--keypoints", default="keypoints")
    p.add_argument("--mots", type=int, default=100, help="taille du lot de départ")
    p.add_argument("--min-videos", type=int, default=6)
    p.add_argument("--tailles", type=int, nargs="+", default=[10, 15, 20, 30, 50])
    p.add_argument("--n-final", type=int, default=20, help="taille du vocabulaire du modèle enregistré")
    p.add_argument("--graines", type=int, default=5, help="nombre de réseaux dans l'ensemble")
    p.add_argument("--plis", type=int, default=3, help="plis pour classer les mots")
    p.add_argument("--graine", type=int, default=0)
    p.add_argument("--remplir", action="store_true")
    p.add_argument("--architecture", choices=["gru", "cnn1d", "transformer", "cnn_gru"], default="cnn1d")
    p.add_argument("--epoques", type=int, default=150)
    p.add_argument("--epoques-selection", type=int, default=80, help="époques max pour le classement des mots (plus rapide)")
    p.add_argument("--min-epoques", type=int, default=40)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--cachee", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--mixup", type=float, default=0.2)
    p.add_argument("--pretrain", action="store_true",
                   help="pré-entraîner sur toutes les vidéos (tous les mots) avant d'ajuster sur les N mots")
    p.add_argument("--comparer-sans-pretrain", action="store_true", help="mesurer aussi les réseaux entraînés de zéro")
    p.add_argument("--refaire-pretrain", action="store_true")
    p.add_argument("--epoques-pretrain", type=int, default=40)
    p.add_argument("--batch-pretrain", type=int, default=32)
    p.add_argument("--lr-ft", type=float, default=1e-3, help="taux d'apprentissage de l'ajustement après pré-entraînement")
    p.add_argument("--test-rapide", action="store_true", help="essai très court (peu d'époques, 2 réseaux)")
    a = p.parse_args()
    if a.test_rapide:
        a.epoques, a.epoques_selection, a.min_epoques, a.patience, a.graines, a.plis = 6, 4, 2, 3, 2, 2
        a.epoques_pretrain = 4
    torch.set_num_threads(max(1, min(6, os.cpu_count() or 1)))

    racine = Path(a.dossier)
    if a.pretrain:  # toutes les vidéos : une seule répartition pour le pré-entraînement et pour l'évaluation
        lignes, _ = charger(racine, 0, 1, a.keypoints)
    else:
        lignes, _ = charger(racine, a.mots, a.min_videos, a.keypoints)
    if len(lignes) < 20:
        raise SystemExit("Pas assez de vidéos. Lance d'abord extraire_keypoints.py.")
    X = np.stack([remplir_manquants(np.load(racine / a.keypoints / f"{r['video']}.npy")) if a.remplir
                  else np.load(racine / a.keypoints / f"{r['video']}.npy") for r in lignes]).astype(np.float32)
    y = np.array([r["mot"] for r in lignes])
    train, val, test = repartir(lignes, a.graine)
    if a.pretrain:
        from collections import Counter
        compte = Counter(y)
        lot = {m for m, n in compte.most_common() if n >= a.min_videos}
        if a.mots > 0:
            lot = {m for m, _ in [(m, n) for m, n in compte.most_common() if n >= a.min_videos][:a.mots]}
        print(f"Lot de départ : {len(lot)} mots (pré-entraînement : tous les {len(set(y))} mots).")
        train_tout, val_tout = train, val
        train, val, test = ([i for i in ids if y[i] in lot] for ids in (train, val, test))
    mots_dev = set(y[train]) | set(y[val])
    test = [i for i in test if y[i] in mots_dev]
    print(f"Train {len(train)} | Val {len(val)} | Test {len(test)} vidéos, {len(mots_dev)} mots.")

    sortie = racine / "resultats_precision"
    sortie.mkdir(exist_ok=True)
    t0 = time.time()

    print("\n1) Classement des mots (validation croisée sur train + val, sans le test) ...")
    classement = classer_mots(X, y, train, val, a)
    with open(sortie / "mots_classes.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["rang", "mot", "f1_hors_pli", "rappel_hors_pli", "videos_train_val"])
        for r, (m, f1, rc, n) in enumerate(classement, 1):
            w.writerow([r, m, round(f1, 3), round(rc, 3), n])

    corps = None
    if a.pretrain:
        print("\n1b) Pré-entraînement sur toutes les vidéos ...")
        corps = pretrainer(X, y, train_tout, val_tout, a, sortie / f"pretrain_{a.architecture}.pt")

    print("\n2) Précision selon le nombre de mots (test) ...")
    tailles = sorted({min(n, len(classement)) for n in a.tailles} | {min(a.n_final, len(classement))})
    lignes_res = []
    for n in tailles:
        mots_n = [m for m, *_ in classement[:n]]
        (sortie / f"mots_N{n}.txt").write_text("\n".join(sorted(mots_n)), encoding="utf-8")
        print(f"\n  --- {n} mots ---")
        final = n == min(a.n_final, len(classement))
        chemin_final = sortie / "modele_gru.pt" if final else None
        if corps is not None:
            res = ensemble_sur(mots_n, X, y, train, val, test, a, chemin_final, fabrique_depuis(corps, a), a.lr_ft, "[pré-entraîné] ")
            if res is not None and a.comparer_sans_pretrain:
                zero = ensemble_sur(mots_n, X, y, train, val, test, a, None, None, None, "[de zéro] ")
                res["zero_accuracy_moy"] = zero["seul_accuracy_moy"]
                res["zero_ensemble_accuracy"] = zero["ensemble_accuracy"]
        else:
            res = ensemble_sur(mots_n, X, y, train, val, test, a, chemin_final)
        if res is None:
            continue
        lignes_res.append(res)
        if "zero_accuracy_moy" in res:
            print(f"  (sans pré-entraînement : un réseau {res['zero_accuracy_moy']:.3f}, ensemble {res['zero_ensemble_accuracy']:.3f})")
        print(f"  {n} mots : un réseau {res['seul_accuracy_moy']:.3f} ± {res['seul_accuracy_ecart']:.3f} | "
              f"ensemble {res['ensemble_accuracy']:.3f} (top-3 {res['ensemble_top3']:.3f}) | hasard {res['hasard']}")

    with open(sortie / "precision_vs_mots.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes_res[0].keys()))
        w.writeheader()
        w.writerows(lignes_res)
    (sortie / "resume.json").write_text(json.dumps({"architecture": a.architecture, "graines": a.graines,
                                                    "duree_s": round(time.time() - t0), "resultats": lignes_res},
                                                   indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Résumé (test) ===")
    print(f"{'mots':>5}{'1 réseau':>12}{'ensemble':>10}{'top-3':>8}{'hasard':>8}")
    for r in lignes_res:
        print(f"{r['mots']:>5}{r['seul_accuracy_moy']:>12.3f}{r['ensemble_accuracy']:>10.3f}{r['ensemble_top3']:>8.3f}{r['hasard']:>8}"
              + (f"   (de zéro : {r['zero_ensemble_accuracy']:.3f})" if "zero_ensemble_accuracy" in r else ""))
    print(f"\nFichiers dans : {sortie}\nModèle enregistré ({min(a.n_final, len(classement))} mots) : {sortie / 'modele_gru.pt'}")
    print("Ensuite : python calibrer_rejet.py --modele WLASL/resultats_precision/modele_gru.pt")


if __name__ == "__main__":
    main()
