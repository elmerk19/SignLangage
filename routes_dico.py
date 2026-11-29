"""SIGNLangage : dictionnaire (signes, vidéos de référence) et contributions."""
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from bd import connexion, maintenant
from etat import dossier_contributions, dossier_wlasl, etat
from fichiers import lire_televersement, verifier_video
from securite import exiger, utilisateur_courant

router = APIRouter()


def _reindexer():
    if etat.get("assistant"):
        etat["assistant"].reconstruire()


def _videos(c, mot):
    return ["/videos/" + r["video"] for r in c.execute("SELECT video FROM signe_videos WHERE mot_en = ? ORDER BY video", (mot,))]


# ------------------------------------------------------------------ dictionnaire
@router.get("/signes", tags=["dictionnaire"])
def lister_signes(q: str = "", categorie: str = "", niveau: str = "", seulement_modele: bool = False):
    """Recherche dans le dictionnaire (mot anglais, français ou arabe)."""
    req = "SELECT mot_en, mot_fr, mot_ar, categorie, niveau, langue, statut, dans_modele FROM signes WHERE 1=1"
    params = []
    if q:
        req += " AND (mot_en LIKE ? OR mot_fr LIKE ? OR mot_ar LIKE ?)"
        params += [f"%{q}%"] * 3
    if categorie:
        req += " AND categorie = ?"
        params.append(categorie)
    if niveau:
        req += " AND niveau = ?"
        params.append(niveau)
    if seulement_modele:
        req += " AND dans_modele = 1"
    with connexion() as c:
        return [dict(r) for r in c.execute(req + " ORDER BY mot_en", params)]


@router.get("/categories", tags=["dictionnaire"])
def categories():
    with connexion() as c:
        return [dict(r) for r in c.execute("SELECT categorie, COUNT(*) AS signes FROM signes GROUP BY categorie ORDER BY categorie")]


@router.get("/signes/{mot_en}", tags=["dictionnaire"])
def fiche_signe(mot_en: str):
    with connexion() as c:
        r = c.execute("SELECT * FROM signes WHERE mot_en = ?", (mot_en,)).fetchone()
        if r is None:
            raise HTTPException(404, "Signe introuvable dans le dictionnaire.")
        fiche = dict(r)
        fiche["videos"] = _videos(c, mot_en)
    fiche["avertissement"] = ("Signe de la langue des signes américaine (ASL). Traduction et définition indicatives"
                              + ("" if fiche["statut"] == "valide" else " : non encore validées par un expert."))
    return fiche


class MajSigne(BaseModel):
    mot_fr: Optional[str] = None
    mot_ar: Optional[str] = None
    definition_fr: Optional[str] = None
    categorie: Optional[str] = None
    niveau: Optional[str] = None
    note: Optional[str] = None
    statut: Optional[str] = None  # a_valider | valide


@router.patch("/signes/{mot_en}", tags=["dictionnaire"])
def modifier_signe(mot_en: str, d: MajSigne, u=Depends(exiger("enseignant", "admin"))):
    """Corrige ou valide une fiche (enseignant ou admin)."""
    champs = {k: v for k, v in d.model_dump().items() if v is not None}
    if champs.get("statut") not in (None, "a_valider", "valide"):
        raise HTTPException(422, "statut : a_valider ou valide.")
    if not champs:
        raise HTTPException(422, "Aucun champ à modifier.")
    with connexion() as c:
        if c.execute("SELECT 1 FROM signes WHERE mot_en = ?", (mot_en,)).fetchone() is None:
            raise HTTPException(404, "Signe introuvable dans le dictionnaire.")
        c.execute("UPDATE signes SET " + ", ".join(f"{k} = ?" for k in champs) + " WHERE mot_en = ?", [*champs.values(), mot_en])
    _reindexer()
    return {"mot_en": mot_en, "modifie": list(champs)}


@router.get("/geste/{video}", tags=["dictionnaire"])
def geste(video: str):
    """Rejoue le geste d'une vidéo de référence : points des mains et du haut du corps (32 images).
    Seules les vidéos du dictionnaire qui ont des points enregistrés sont disponibles. Aucun visage."""
    import numpy as np
    from entrainer_svm import remplir_manquants

    with connexion() as c:
        r = c.execute("SELECT chemin FROM signe_videos WHERE video = ?", (video,)).fetchone()
    if r is None or r["chemin"].startswith("contrib:"):
        raise HTTPException(404, "Pas de geste enregistré pour cette vidéo.")
    fichier = dossier_wlasl() / "keypoints" / f"{video}.npy"
    if not fichier.exists():
        raise HTTPException(404, "Pas de geste enregistré pour cette vidéo.")
    brut = np.load(fichier).astype(np.float32)
    seq = remplir_manquants(brut)

    def pts(a, n):  # (images, n*3) -> liste d'images, chaque image = n points [x, y]
        return np.round(a.reshape(len(a), n, 3)[:, :, :2], 3).tolist()

    return {"video": video, "images": int(len(seq)),
            "main_gauche": pts(seq[:, 0:63], 21), "main_droite": pts(seq[:, 63:126], 21), "pose": pts(seq[:, 126:147], 7),
            "visible_gauche": (brut[:, 147] > 0.5).astype(int).tolist(), "visible_droite": (brut[:, 148] > 0.5).astype(int).tolist(),
            "aide": "pose = nez, épaule g., épaule d., coude g., coude d., poignet g., poignet d. Coordonnées en largeurs d'épaules."}


@router.get("/videos/{video}", tags=["dictionnaire"])
def video_reference(video: str):
    """Vidéo de référence d'un signe (seulement celles enregistrées dans le dictionnaire)."""
    with connexion() as c:
        r = c.execute("SELECT chemin FROM signe_videos WHERE video = ?", (video,)).fetchone()
    if r is None:
        raise HTTPException(404, "Vidéo introuvable.")
    if r["chemin"].startswith("contrib:"):
        fichier = dossier_contributions() / r["chemin"][8:]
    else:
        fichier = dossier_wlasl() / r["chemin"]
    if not fichier.exists():
        raise HTTPException(404, "Fichier vidéo absent du disque.")
    return FileResponse(fichier, media_type="video/mp4" if fichier.suffix != ".webm" else "video/webm")


# ------------------------------------------------------------------ contributions
@router.post("/contributions", status_code=201, tags=["contributions"])
def proposer(mot_en: str = Form(...), mot_fr: str = Form(""), mot_ar: str = Form(""), definition_fr: str = Form(""),
             note: str = Form(""), video: Optional[UploadFile] = File(None), u=Depends(exiger())):
    """Propose un signe ou une correction. Elle reste « en attente » jusqu'à la décision d'un enseignant ou d'un admin.
    Une entrée validée enrichit le dictionnaire mais n'apprend rien au modèle de reconnaissance."""
    mot_en = mot_en.strip()
    if not mot_en:
        raise HTTPException(422, "mot_en est obligatoire.")
    nom_fichier = None
    if video is not None and video.filename:
        contenu = lire_televersement(video)
        suffixe = verifier_video(contenu, video.filename)
        nom_fichier = f"{uuid.uuid4().hex}{suffixe}"
        (dossier_contributions() / nom_fichier).write_bytes(contenu)
    with connexion() as c:
        cur = c.execute("""INSERT INTO contributions (auteur_id, mot_en, mot_fr, mot_ar, definition_fr, note, fichier_video, date)
                           VALUES (?,?,?,?,?,?,?,?)""",
                        (u["id"], mot_en, mot_fr, mot_ar, definition_fr, note, nom_fichier, maintenant()))
    return {"id": cur.lastrowid, "statut": "en_attente"}


@router.get("/contributions", tags=["contributions"])
def lister_contributions(statut: str = "", u=Depends(exiger())):
    """Enseignant / admin : toutes les contributions. Apprenant : les siennes."""
    req, params = "SELECT c.*, u.pseudo AS auteur FROM contributions c LEFT JOIN users u ON u.id = c.auteur_id WHERE 1=1", []
    if u["role"] == "apprenant":
        req += " AND c.auteur_id = ?"
        params.append(u["id"])
    if statut:
        req += " AND c.statut = ?"
        params.append(statut)
    with connexion() as c:
        lignes = [dict(r) for r in c.execute(req + " ORDER BY c.id DESC", params)]
    for r in lignes:
        r["a_video"] = bool(r.pop("fichier_video"))
    return lignes


@router.get("/contributions/{cid}/video", tags=["contributions"])
def video_contribution(cid: int, u=Depends(exiger())):
    with connexion() as c:
        r = c.execute("SELECT auteur_id, fichier_video FROM contributions WHERE id = ?", (cid,)).fetchone()
    if r is None or not r["fichier_video"]:
        raise HTTPException(404, "Pas de vidéo pour cette contribution.")
    if u["role"] == "apprenant" and r["auteur_id"] != u["id"]:
        raise HTTPException(403, "Cette vidéo est privée.")
    return FileResponse(dossier_contributions() / r["fichier_video"])


class Decision(BaseModel):
    statut: str  # validee | rejetee
    motif: str = ""


@router.patch("/contributions/{cid}", tags=["contributions"])
def decider(cid: int, d: Decision, u=Depends(exiger("enseignant", "admin"))):
    if d.statut not in ("validee", "rejetee"):
        raise HTTPException(422, "statut : validee ou rejetee.")
    if d.statut == "rejetee" and not d.motif.strip():
        raise HTTPException(422, "Indique un motif de rejet.")
    with connexion() as c:
        r = c.execute("SELECT * FROM contributions WHERE id = ?", (cid,)).fetchone()
        if r is None:
            raise HTTPException(404, "Contribution introuvable.")
        if r["statut"] != "en_attente":
            raise HTTPException(409, "Cette contribution a déjà été traitée.")
        c.execute("UPDATE contributions SET statut=?, motif=?, validateur_id=?, date_decision=? WHERE id=?",
                  (d.statut, d.motif, u["id"], maintenant(), cid))
        if d.statut == "validee":
            c.execute("INSERT OR IGNORE INTO signes (mot_en) VALUES (?)", (r["mot_en"],))
            for champ in ("mot_fr", "mot_ar", "definition_fr", "note"):
                if r[champ]:
                    c.execute(f"UPDATE signes SET {champ} = ? WHERE mot_en = ?", (r[champ], r["mot_en"]))
            c.execute("UPDATE signes SET statut='valide', source=? WHERE mot_en = ?", (f"Contribution n°{cid} validée", r["mot_en"]))
            if r["fichier_video"]:
                c.execute("INSERT OR IGNORE INTO signe_videos (mot_en, video, chemin) VALUES (?,?,?)",
                          (r["mot_en"], f"contrib-{cid}", "contrib:" + r["fichier_video"]))
    if d.statut == "validee":
        _reindexer()
    return {"id": cid, "statut": d.statut}
