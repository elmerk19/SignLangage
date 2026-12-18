"""SIGNLangage : API (FastAPI) de reconnaissance et d'apprentissage de la langue des signes.

Installation : python -m pip install fastapi uvicorn python-multipart pyjwt scikit-learn
               (facultatif : pypdf pour lire des PDF dans docs/, sentence-transformers + faiss-cpu pour le RAG multilingue)
Lancement    : python -m uvicorn api:app --reload --port 8000
               puis ouvre http://localhost:8000/docs pour tester dans le navigateur.
Premier admin: python creer_admin.py

Réglages (variables d'environnement SIGNLANGAGE_<NOM> ; les anciens SIGNLETTER_<NOM> fonctionnent encore) :
    MODELE   modele_gru.pt        (défaut : WLASL/resultats_gru_30mots_remplir_cnn1d/modele_gru.pt)
    DICT     dictionnaire.csv     (défaut : dictionnaire.csv)
    FICHES   fiches.csv           (défaut : fiches.csv ; voir creer_fiches.py)
    WLASL    dossier du dataset   (défaut : WLASL ; vidéos de référence et points clés du coach)
    DOCS     dossier des documents du RAG (défaut : docs)
    BASE     base SQLite          (défaut : signlangage.db)
    SIMULE   1 = faux détecteur de points clés, pour tester sans MediaPipe
    LLM      aucun | ollama | groq  (voir rag.py)        EMBED   tfidf | multilingue
    SECRET   clé de signature des jetons de connexion (sinon générée dans .secret_signlangage)
    CORS     origines autorisées, séparées par des virgules (défaut : localhost 5173 et 3000)
    EMBED    embeddings (RAG vectoriel, défaut) | tfidf
Exemple PowerShell :  $env:SIGNLANGAGE_MODELE = "WLASL\\resultats_gru_100mots_remplir\\modele_gru.pt"

Modules : comptes (/auth, /moi), reconnaissance (/reconnaitre, /historique), dictionnaire (/signes, /videos),
          apprentissage (/lecons, /quiz, /revision, /progression, /exercice), assistant (/assistant),
          contributions (/contributions), administration (/admin/...).
"""
import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import routes_comptes
import routes_dico
import routes_learn
from analyse import ajouter_statut, analyser
from bd import charger_signes, connexion, init_db, maintenant, reglage
from etat import dossier_wlasl, etat
from rag import Assistant
from securite import exiger, utilisateur_courant

VERSION = "1.0"


@asynccontextmanager
async def demarrage(app):
    from coach import Coach
    from reconnaissance import Reconnaisseur

    complet = Path("WLASL/modele_complet.pt")
    chemin_modele = reglage("MODELE") or (str(complet) if complet.exists() else "WLASL/resultats_gru_30mots_remplir_cnn1d/modele_gru.pt")
    if not Path(chemin_modele).exists():
        raise RuntimeError(f"Modèle introuvable : {chemin_modele}. Entraîne-le avec entrainer_gru.py "
                           "ou règle SIGNLANGAGE_MODELE.")
    init_db()
    rec = Reconnaisseur(chemin_modele, reglage("DICT", "dictionnaire.csv"), simule=reglage("SIMULE") == "1")

    def traduction_depuis_la_base(mot):  # les corrections des enseignants sont prises en compte tout de suite
        with connexion() as c:
            r = c.execute("SELECT mot_fr, mot_ar FROM signes WHERE mot_en = ?", (mot,)).fetchone()
        if r and (r["mot_fr"] or r["mot_ar"]):
            return r["mot_fr"], r["mot_ar"]
        return rec.traductions.get(mot, ("", ""))

    rec.traduction_externe = traduction_depuis_la_base
    charger_signes(reglage("FICHES", "fiches.csv"), dossier_wlasl(), mots_modele=rec.classes)
    etat.update(reconnaisseur=rec, chemin_modele=chemin_modele, assistant=Assistant(),
                coach=Coach(dossier_wlasl(), rec.classes))
    yield


app = FastAPI(title="SIGNLangage", version=VERSION, lifespan=demarrage,
              description="Reconnaissance et apprentissage de signes isolés (ASL). Résultats indicatifs.")
origines = (reglage("CORS") or "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173").split(",")
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in origines], allow_methods=["*"], allow_headers=["*"])
app.include_router(routes_comptes.router)
app.include_router(routes_dico.router)
app.include_router(routes_learn.router)


# ------------------------------------------------------------------ état de l'API
@app.get("/sante", tags=["reconnaissance"])
def sante():
    r, a, co = etat["reconnaisseur"], etat["assistant"], etat["coach"]
    return {"ok": True, "application": "SIGNLangage", "version": VERSION, "modele": etat["chemin_modele"],
            "mots": len(r.classes), "calibre": r.calibre, "seuil": r.seuil, "detecteur_simule": reglage("SIMULE") == "1",
            "assistant": {"passages": len(a.passages), "recherche": a.info_backend, "llm": a.llm, "seuil": a.seuil},
            "coach_disponible": co.disponible}


@app.get("/mots", tags=["reconnaissance"])
def mots():
    """Les mots que le modèle sait reconnaître, avec leurs traductions."""
    r = etat["reconnaisseur"]
    return [r.traduction(m) for m in r.classes]


# ------------------------------------------------------------------ reconnaissance
@app.post("/reconnaitre", tags=["reconnaissance"])
def reconnaitre(video: UploadFile = File(...), u=Depends(utilisateur_courant)):
    """Reçoit une courte vidéo (champ « video »). Renvoie les 3 mots les plus probables, un statut
    (reconnu / incertain / video_inexploitable) et un message. La vidéo est supprimée juste après l'analyse.
    Visiteur ou connecté : seul un utilisateur connecté garde le nom du fichier dans son historique."""
    res = ajouter_statut(analyser(video))
    meilleur = res["predictions"][0]
    with connexion() as c:
        c.execute("""INSERT INTO historique (user_id, date, fichier, mot, fr, ar, confiance, statut, modele)
                     VALUES (?,?,?,?,?,?,?,?,?)""",
                  (u["id"] if u else None, maintenant(), video.filename if u else None, meilleur["mot"], meilleur["fr"],
                   meilleur["ar"], meilleur["confiance"], res["statut"], Path(etat["chemin_modele"]).parent.name))
    return res


@app.websocket("/reconnaitre/direct")
async def reconnaitre_direct(ws: WebSocket):
    """Flux webcam : le client envoie des images JPEG, le serveur répond avec le mot le plus probable.

    Fenêtre glissante de 32 trames. Aucune image n'est enregistrée. L'historique n'est pas alimenté
    (trop de prédictions) : utilise /reconnaitre pour une analyse à garder."""
    await ws.accept()
    rec = etat["reconnaisseur"]
    tampon = rec.nouveau_tampon()
    dernier = 0.0

    def etape(data, maintenant_ts, depuis):
        from extraire_keypoints import image_depuis_octets

        frame = image_depuis_octets(data)
        rec.ajouter_direct(tampon, frame)
        if not tampon.pret() or maintenant_ts - depuis < 0.28:
            return None
        res = ajouter_statut(rec.depuis_sequence(tampon.sequence()))
        res.pop("_sequence", None)
        return res

    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if not data:
                continue
            try:
                res = await asyncio.to_thread(etape, data, time.time(), dernier)
            except ValueError:
                await ws.send_json({"erreur": "image illisible"})
                continue
            if res is not None:
                await ws.send_json(res)
                dernier = time.time()
    except WebSocketDisconnect:
        return


@app.get("/historique", tags=["reconnaissance"])
def historique(limite: int = 20, tous: bool = False, u=Depends(exiger())):
    """Ton historique. Un admin peut voir celui de tous avec ?tous=true (visiteurs inclus)."""
    limite = max(1, min(limite, 200))
    if tous and u["role"] != "admin":
        raise HTTPException(403, "Seul un administrateur peut voir tout l'historique.")
    with connexion() as c:
        if tous:
            lignes = c.execute("SELECT * FROM historique ORDER BY id DESC LIMIT ?", (limite,)).fetchall()
        else:
            lignes = c.execute("SELECT * FROM historique WHERE user_id = ? ORDER BY id DESC LIMIT ?", (u["id"], limite)).fetchall()
    return [dict(r) for r in lignes]


@app.delete("/historique", status_code=204, tags=["reconnaissance"])
def effacer_historique(u=Depends(exiger())):
    with connexion() as c:
        c.execute("DELETE FROM historique WHERE user_id = ?", (u["id"],))


# ------------------------------------------------------------------ assistant
class Question(BaseModel):
    question: str


@app.post("/assistant", tags=["assistant"])
def assistant(d: Question, u=Depends(utilisateur_courant)):
    """Pose une question sur un signe, le dictionnaire ou le projet. L'assistant répond à partir des fiches et des
    documents, cite ses sources, ou répond qu'il ne sait pas."""
    if not d.question.strip():
        raise HTTPException(422, "La question est vide.")
    if len(d.question) > 500:
        raise HTTPException(422, "Question trop longue (500 caractères maximum).")
    res = etat["assistant"].repondre(d.question)
    # vidéos de référence des signes cités dans les sources (2 signes au plus, 2 vidéos par signe)
    res["signes"] = []
    if not res["abstention"]:
        with connexion() as c:
            for s in res["sources"]:
                if not s["id"].startswith("fiche:") or len(res["signes"]) >= 2:
                    continue
                mot = s["id"][len("fiche:"):]
                vids = ["/videos/" + r["video"] for r in c.execute(
                    "SELECT video FROM signe_videos WHERE mot_en = ? ORDER BY video LIMIT 2", (mot,))]
                if vids:
                    res["signes"].append({"mot_en": mot, "titre": s["titre"], "videos": vids})
    with connexion() as c:
        c.execute("""INSERT INTO questions_assistant (user_id, date, question, abstention, sources, llm, fidele)
                     VALUES (?,?,?,?,?,?,?)""",
                  (u["id"] if u else None, maintenant(), d.question if u else None, int(res["abstention"]),
                   ",".join(s["id"] for s in res["sources"]), res["llm"], None if res["fidele"] is None else int(res["fidele"])))
    return res
