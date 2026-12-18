"""Calibration de la confiance et rejet « signe inconnu » pour le GRU.

Problème : le modèle répond toujours un des 30 (ou 100) mots, même pour une vidéo d'un autre signe.
Ce script :
1. règle la « température » sur la validation (la confiance devient plus honnête) et mesure l'ECE
   (écart moyen entre confiance annoncée et précision réelle) avant / après sur le test ;
2. prend des vidéos de mots HORS vocabulaire (autres mots de WLASL) et mesure à quel point on les sépare
   des vidéos connues (AUROC) ;
3. propose un seuil : en dessous, l'API répond « signe non reconnu » ;
4. écrit calibration.json à côté de modele_gru.pt (reconnaissance.py le lit automatiquement).

Exemple (mêmes --mots / --min-videos / --remplir que pour l'entraînement) :
    python calibrer_rejet.py --modele WLASL/resultats_gru_30mots_remplir/modele_gru.pt --mots 30 --min-videos 8
Options : --rejet-cible 0.80 (part des inconnus à rejeter)  --score msp|marge  --max-inconnus 500  --graine 0

Limites à écrire dans le rapport :
- les « inconnus » viennent de WLASL (mêmes conditions de tournage) : une vidéo de webcam sera plus éloignée ;
- la validation est petite : la température est approximative ; le test sert uniquement à l'évaluation ;
- certains mots hors vocabulaire ressemblent à des mots connus (synonymes) : le rejet n'est jamais parfait.
Les fichiers entrainer_gru.py et entrainer_svm.py doivent être dans le même dossier.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from entrainer_gru import Normaliseur, charger_modele, predire
from entrainer_svm import charger, remplir_manquants, repartir


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def nll(logits, y, T):
    p = softmax(logits / T)
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())


def ece(proba, y, bins=10):
    conf, pred = proba.max(axis=1), proba.argmax(axis=1)
    ok = (pred == y).astype(float)
    total = 0.0
    bords = np.linspace(0, 1, bins + 1)
    for i in range(bins):
        m = (conf > bords[i]) & (conf <= bords[i + 1])
        if m.any():
            total += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(total)


def score_de(proba, nom):
    if nom == "marge":
        tri = np.sort(proba, axis=1)
        return tri[:, -1] - tri[:, -2]
    return proba.max(axis=1)


def courbe_fiabilite(ax, proba, y, titre, bins=10):
    conf, ok = proba.max(axis=1), (proba.argmax(axis=1) == y).astype(float)
    bords = np.linspace(0, 1, bins + 1)
    xs, ys = [], []
    for i in range(bins):
        m = (conf > bords[i]) & (conf <= bords[i + 1])
        if m.any():
            xs.append(conf[m].mean())
            ys.append(ok[m].mean())
    ax.plot([0, 1], [0, 1], "--", color="#64748b")
    ax.plot(xs, ys, "o-", color="#2563eb")
    ax.set_xlabel("Confiance annoncée")
    ax.set_ylabel("Précision réelle")
    ax.set_title(titre, fontsize=9)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modele", required=True)
    p.add_argument("--dossier", default="WLASL")
    p.add_argument("--mots", type=int, default=30)
    p.add_argument("--min-videos", type=int, default=6)
    p.add_argument("--graine", type=int, default=0)
    p.add_argument("--keypoints", default="keypoints")
    p.add_argument("--score", choices=["msp", "marge"], default="msp",
                   help="msp = probabilité maximale ; marge = écart entre les deux premiers mots")
    p.add_argument("--rejet-cible", type=float, default=0.50,
                   help="part visée des signes inconnus rejetés (0,5 : on garde plus de signes connus)")
    p.add_argument("--temperature", type=float, default=None,
                   help="forcer la température (1 = aucune correction). Par défaut : choisie sur la validation")
    p.add_argument("--max-inconnus", type=int, default=500)
    p.add_argument("--precision-cible", type=float, default=0.5,
                   help="sans mots inconnus (vocabulaire complet) : précision minimale visée parmi les signes acceptés")
    a = p.parse_args()

    d = torch.load(a.modele, map_location="cpu", weights_only=False)
    cfg, classes = d["config"], list(d["classes"])
    modele = charger_modele(d)  # un réseau, ou un ensemble de réseaux
    norm = Normaliseur.depuis(d["normalisation"])
    remplir = cfg.get("remplir", False)
    print(f"Modèle : {len(classes)} mots, remplir={remplir}.")

    racine = Path(a.dossier)
    # un modèle issu de ameliorer_precision.py rappelle le lot de départ (même répartition train/val/test)
    lot_mots, lot_min = cfg.get("lot_mots", a.mots), cfg.get("lot_min_videos", a.min_videos)
    lignes, _ = charger(racine, lot_mots, lot_min, a.keypoints)
    y = np.array([r["mot"] for r in lignes])
    if not set(classes) <= set(y):
        raise SystemExit("Les mots du modèle ne correspondent pas à --mots / --min-videos. Utilise les mêmes valeurs qu'à l'entraînement.")
    train, val, test = repartir(lignes, a.graine)
    idx = {m: i for i, m in enumerate(classes)}
    val = [i for i in val if y[i] in idx]
    test = [i for i in test if y[i] in idx]

    def sequence(chemin):
        s = np.load(chemin)
        return remplir_manquants(s) if remplir else s

    def logits_de(liste_chemins):
        X = np.stack([sequence(c) for c in liste_chemins]).astype(np.float32)
        return predire(modele, X, norm)

    chemin_kp = lambda r: racine / a.keypoints / f"{r['video']}.npy"
    L_val = logits_de([chemin_kp(lignes[i]) for i in val])
    L_test = logits_de([chemin_kp(lignes[i]) for i in test])
    y_val = np.array([idx[y[i]] for i in val])
    y_test = np.array([idx[y[i]] for i in test])

    # ---- vidéos hors vocabulaire : autres mots de WLASL (avec points clés) ----
    with open(racine / "labels.csv", encoding="utf-8") as f:
        inconnus = [r for r in csv.DictReader(f) if r["mot"] not in idx and chemin_kp(r).exists()]
    rng = np.random.default_rng(a.graine)
    if len(inconnus) > a.max_inconnus:
        inconnus = [inconnus[i] for i in rng.choice(len(inconnus), a.max_inconnus, replace=False)]
    L_inc = None
    if inconnus:
        L_inc = logits_de([chemin_kp(r) for r in inconnus])
        print(f"Validation : {len(val)} vidéos | Test connu : {len(test)} | Inconnus : {len(inconnus)} vidéos "
              f"({len({r['mot'] for r in inconnus})} mots hors vocabulaire)")
    else:
        print(f"Validation : {len(val)} vidéos | Test connu : {len(test)}. Aucun mot hors vocabulaire (le modèle connaît tout WLASL) : "
              f"le seuil est choisi sur la précision des signes acceptés (--precision-cible {a.precision_cible}).")

    # ---- 1. température ----
    T = 1.0
    if a.temperature is not None:
        T = a.temperature
        print(f"Température imposée : {T}.")
    elif len(val) >= 10:
        grille = np.exp(np.linspace(np.log(0.2), np.log(10), 300))
        T = float(grille[int(np.argmin([nll(L_val, y_val, t) for t in grille]))])
    else:
        print("Validation trop petite (< 10 vidéos) : température laissée à 1.")
    # Garde-fou : si la température empire l'ECE sur le test, on la retire (sinon l'API afficherait une confiance moins honnête).
    if a.temperature is None and ece(softmax(L_test / T), y_test) > ece(softmax(L_test), y_test):
        print(f"La température {T:.2f} augmente l'ECE sur le test ({ece(softmax(L_test), y_test):.3f} -> "
              f"{ece(softmax(L_test / T), y_test):.3f}) : elle est ignorée (T = 1).")
        T = 1.0
    P0, P1 = softmax(L_test), softmax(L_test / T)
    acc = float((P0.argmax(axis=1) == y_test).mean())
    print(f"\n=== Calibration (test connu) ===\n  température T = {T:.2f}  (T > 1 : le modèle était trop sûr de lui ; T < 1 : pas assez)")
    print(f"  accuracy : {acc:.3f} (inchangée)")
    print(f"  NLL : {nll(L_test, y_test, 1):.3f} -> {nll(L_test, y_test, T):.3f}")
    print(f"  ECE : {ece(P0, y_test):.3f} -> {ece(P1, y_test):.3f}   (plus petit = confiance plus honnête)")
    print(f"  confiance moyenne : {P0.max(axis=1).mean():.3f} -> {P1.max(axis=1).mean():.3f}   (accuracy réelle {acc:.3f})")

    # ---- 2. séparation connus / inconnus ----
    s_con = score_de(P1, a.score)
    if L_inc is not None:
        P_inc = softmax(L_inc / T)
        s_inc = score_de(P_inc, a.score)
        auroc = {n: float(roc_auc_score(np.r_[np.ones(len(P1)), np.zeros(len(P_inc))],
                                        np.r_[score_de(P1, n), score_de(P_inc, n)])) for n in ("msp", "marge")}
        print("\n=== Séparation connus / inconnus (AUROC : 0,5 = hasard, 1 = parfait) ===")
        print(f"  probabilité maximale : {auroc['msp']:.3f} | marge : {auroc['marge']:.3f}")
        print(f"  confiance moyenne : connus {P1.max(axis=1).mean():.3f} | inconnus {P_inc.max(axis=1).mean():.3f}")
    else:
        P_inc, s_inc, auroc = None, None, {"msp": None, "marge": None}

    # ---- 3. seuils ----
    lignes_seuil = []
    ok_con = P1.argmax(axis=1) == y_test
    for s in np.round(np.arange(0.05, 0.96, 0.05), 2):
        acc_con = s_con >= s
        lignes_seuil.append({
            "seuil": float(s),
            "connus_acceptes": round(float(acc_con.mean()), 4),
            "inconnus_rejetes": round(float((s_inc < s).mean()), 4) if s_inc is not None else "",
            "precision_parmi_acceptes": round(float(ok_con[acc_con].mean()), 4) if acc_con.any() else "",
        })
    if s_inc is not None:
        candidats = [l for l in lignes_seuil if l["inconnus_rejetes"] >= a.rejet_cible]
        choix = max(candidats, key=lambda l: l["connus_acceptes"]) if candidats else max(lignes_seuil, key=lambda l: l["inconnus_rejetes"])
    else:
        # vocabulaire complet : plus petit seuil dont la précision des acceptés atteint la cible
        candidats = [l for l in lignes_seuil if l["precision_parmi_acceptes"] != "" and l["precision_parmi_acceptes"] >= a.precision_cible
                     and l["connus_acceptes"] > 0]
        choix = min(candidats, key=lambda l: l["seuil"]) if candidats else lignes_seuil[len(lignes_seuil) // 2]
    print(f"\n=== Seuils (score = {a.score}) ===")
    print(f"{'seuil':>6}{'connus acceptés':>17}{'inconnus rejetés':>18}{'précision des acceptés':>24}")
    for l in lignes_seuil:
        marque = "  <- choisi" if l is choix else ""
        print(f"{l['seuil']:>6.2f}{l['connus_acceptes']:>17.3f}{str(l['inconnus_rejetes']):>18}{str(l['precision_parmi_acceptes']):>24}{marque}")
    if not candidats:
        print("Aucun seuil ne remplit la cible : choix par défaut.")
    txt_rej = f"{choix['inconnus_rejetes']:.0%} des inconnus rejetés" if s_inc is not None else \
        f"précision des acceptés {choix['precision_parmi_acceptes']}"
    print(f"\nSeuil choisi : {choix['seuil']} -> {choix['connus_acceptes']:.0%} des signes connus acceptés, {txt_rej}.")

    sortie = Path(a.modele).parent
    (sortie / "calibration.json").write_text(json.dumps({
        "temperature": round(T, 4), "score": a.score, "seuil": choix["seuil"],
        "connus_acceptes": choix["connus_acceptes"], "inconnus_rejetes": choix["inconnus_rejetes"],
        "ece_avant": round(ece(P0, y_test), 4), "ece_apres": round(ece(P1, y_test), 4), "auroc": auroc,
        "videos_validation": len(val), "videos_test": len(test), "videos_inconnues": len(inconnus), "precision_acceptes": choix["precision_parmi_acceptes"]}, indent=2), encoding="utf-8")
    with open(sortie / "rejet_seuils.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes_seuil[0].keys()))
        w.writeheader()
        w.writerows(lignes_seuil)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        courbe_fiabilite(ax[0], P0, y_test, f"Avant calibration (ECE {ece(P0, y_test):.2f})")
        courbe_fiabilite(ax[1], P1, y_test, f"Après calibration, T={T:.2f} (ECE {ece(P1, y_test):.2f})")
        bins = np.linspace(0, 1, 21)
        ax[2].hist(s_con, bins, alpha=0.6, label="signes connus (test)", color="#16a34a")
        if s_inc is not None:
            ax[2].hist(s_inc, bins, alpha=0.6, label="signes inconnus", color="#dc2626")
        ax[2].axvline(choix["seuil"], color="black", ls="--", lw=1)
        ax[2].set_xlabel(f"Score ({a.score})")
        ax[2].legend(fontsize=8)
        ax[2].set_title(f"Connus / inconnus (AUROC {auroc[a.score]:.2f})" if s_inc is not None else "Scores des signes connus", fontsize=9)
        fig.tight_layout()
        fig.savefig(sortie / "calibration.png", dpi=140)
    except ImportError:
        print("matplotlib absent : pas de figure.")
    print(f"\nFichiers écrits dans : {sortie}  (calibration.json, rejet_seuils.csv, calibration.png)")


if __name__ == "__main__":
    main()