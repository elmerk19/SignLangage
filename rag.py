"""SIGNLangage : assistant documentaire (RAG) avec citations, abstention et LLM optionnel.

Chaîne : fiches du dictionnaire + documents (docs/*.md, *.txt, *.pdf) -> passages -> embeddings
         -> recherche des plus proches (FAISS ou cosinus). TF-IDF seulement si EMBED=tfidf.
         -> si rien d'assez proche : « je ne sais pas » (le LLM n'est même pas appelé)
         -> sinon réponse construite à partir des passages, avec leurs sources.

Réglages (variables d'environnement SIGNLANGAGE_<NOM>) :
    EMBED         embeddings (défaut : sentence-transformers + index vectoriel + rerank lexical)
                  | tfidf (sans téléchargement, tests) | multilingue (alias de embeddings)
    EMBED_MODELE  modèle sentence-transformers (défaut : paraphrase-multilingual-MiniLM-L12-v2)
    RAG_INDEX     dossier de cache de l'index (défaut : rag_index)
    LLM           aucun (défaut) | ollama | groq
    OLLAMA_URL    http://localhost:11434      OLLAMA_MODELE   llama3.2:3b
    GROQ_CLE      clé API Groq (ou GROQ_API_KEY)   GROQ_MODELE   llama-3.1-8b-instant (à adapter si Groq change ses modèles)
    RAG_SEUIL     score minimal pour répondre (sinon abstention). Valeur par défaut ou lue dans rag_seuil.json
                  (créé par evaluer_rag.py).
    DOCS          dossier des documents (défaut : docs)
Le LLM ne reçoit que du texte (la question et les passages), jamais de vidéo.
"""
import hashlib
import json
import os
import re
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from bd import connexion, reglage

MOTS_VIDES = set("""le la les l un une des du de d et est sont que qui quoi quel quelle quels quelles comment dit on en pour par sur
dans au aux ce cet cette ces se sa son ses à a y il elle ils elles je tu nous vous mon ma mes ou où mais donc ni car pas plus
the a an is are of to in on for how do you what does mean signe signes langue des""".split())
MESSAGE_ABSTENTION = ("Je ne trouve pas cette information dans les fiches et les documents de SIGNLangage. "
                      "Je préfère ne pas inventer de réponse.")
CONSIGNE = ("Tu es l'assistant de SIGNLangage, une application d'apprentissage de la langue des signes. "
            "Réponds uniquement à partir des extraits fournis, dans la langue de la question, en 3 phrases maximum. "
            "Après chaque information, cite l'extrait utilisé entre crochets, par exemple [fiche:doctor]. "
            "Si les extraits ne contiennent pas la réponse, réponds exactement : Je ne sais pas. "
            "N'invente jamais une traduction ni une définition.")


def _normaliser(t: str) -> list:
    t = re.sub(r"[^\w\s]", " ", t.lower())
    return [m for m in t.split() if m not in MOTS_VIDES and len(m) > 1]


def decouper(texte: str, taille: int = 700, recouvrement: int = 140) -> list:
    """Découpe un texte en passages avec recouvrement, en gardant les paragraphes entiers."""
    morceaux, courant = [], ""
    for para in re.split(r"\n\s*\n", texte):
        para = para.strip()
        if not para:
            continue
        if courant and len(courant) + len(para) > taille:
            morceaux.append(courant)
            courant = courant[-recouvrement:].lstrip() if recouvrement and len(courant) > recouvrement else ""
        courant = (courant + "\n" + para).strip() if courant else para
        while len(courant) > 1.5 * taille:
            coupe = courant.rfind(". ", 0, taille)
            coupe = coupe + 1 if coupe > 0 else taille
            morceaux.append(courant[:coupe].strip())
            courant = courant[max(0, coupe - recouvrement):].strip() if recouvrement else courant[coupe:].strip()
            if len(courant) <= recouvrement:
                break
    if courant:
        morceaux.append(courant)
    return morceaux


def lire_document(chemin: Path) -> str:
    if chemin.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            print(f"[rag] pypdf absent : {chemin.name} ignoré (python -m pip install pypdf).")
            return ""
        return "\n\n".join((p.extract_text() or "") for p in PdfReader(str(chemin)).pages)
    return chemin.read_text(encoding="utf-8", errors="ignore")


class Assistant:
    def __init__(self, dossier_docs=None):
        self.dossier_docs = Path(dossier_docs or reglage("DOCS", "docs"))
        self.llm = (reglage("LLM", "aucun") or "aucun").lower()
        self.backend_demande = (reglage("EMBED", "embeddings") or "embeddings").lower()
        self.dossier_index = Path(reglage("RAG_INDEX", "rag_index"))
        self.backend = "tfidf"
        self.info_backend = ""
        self._seuil_force = reglage("RAG_SEUIL")
        self.reconstruire()

    # ------------------------------------------------------------------ index
    def _passages_fiches(self) -> list:
        sortie = []
        with connexion() as c:
            for r in c.execute("SELECT * FROM signes ORDER BY mot_en"):
                if not (r["mot_fr"] or r["mot_ar"] or r["definition_fr"]):
                    continue
                valide = "validée par un expert" if r["statut"] == "valide" else "non encore validée par un expert"
                modele = ("Le modèle de reconnaissance de SIGNLangage sait reconnaître ce signe."
                          if r["dans_modele"] else "Le modèle de reconnaissance ne reconnaît pas ce signe (dictionnaire seulement).")
                texte = (f"Signe « {r['mot_en']} » ({r['langue']}). Français : {r['mot_fr'] or 'non renseigné'}. "
                         f"Arabe : {r['mot_ar'] or 'non renseigné'}. Définition : {r['definition_fr'] or 'non renseignée'} "
                         f"Catégorie : {r['categorie']}. Niveau : {r['niveau']}. Fiche {valide}. {modele}")
                sortie.append({"id": f"fiche:{r['mot_en']}", "titre": f"{r['mot_en']} / {r['mot_fr']} / {r['mot_ar']}",
                               "texte": texte, "type": "fiche", "mot_en": r["mot_en"], "mot_fr": r["mot_fr"],
                               "mot_ar": r["mot_ar"], "definition": r["definition_fr"], "valide": r["statut"] == "valide",
                               "dans_modele": bool(r["dans_modele"])})
        return sortie

    def _passages_documents(self) -> list:
        sortie = []
        if self.dossier_docs.exists():
            for f in sorted(self.dossier_docs.iterdir()):
                if f.suffix.lower() in (".md", ".txt", ".pdf"):
                    for i, morceau in enumerate(decouper(lire_document(f)), 1):
                        sortie.append({"id": f"doc:{f.stem}#{i}", "titre": f.name, "texte": morceau, "type": "doc"})
        return sortie

    def _empreinte(self, textes: list) -> str:
        h = hashlib.sha256()
        for t in textes:
            h.update(t.encode("utf-8", errors="ignore"))
            h.update(b"\0")
        return h.hexdigest()[:16]

    def _indexer_tfidf(self, textes: list):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vecteur_mots = TfidfVectorizer(tokenizer=_normaliser, token_pattern=None, lowercase=False, sublinear_tf=True)
        self._vecteur_car = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, strip_accents="unicode")
        self._mat_mots = self._vecteur_mots.fit_transform(textes)
        self._mat_car = self._vecteur_car.fit_transform(textes)

    def _scores_tfidf(self, question: str) -> np.ndarray:
        sm = (self._mat_mots @ self._vecteur_mots.transform([question]).T).toarray().ravel()
        sc = (self._mat_car @ self._vecteur_car.transform([question]).T).toarray().ravel()
        return 0.6 * sm + 0.4 * sc

    def reconstruire(self):
        self.passages = self._passages_fiches() + self._passages_documents()
        textes = [p["texte"] for p in self.passages]
        self.backend, self.info_backend = "tfidf", "TF-IDF (mots + caractères), sans téléchargement"
        self._vecteur_mots = self._vecteur_car = self._mat_mots = self._mat_car = None
        self._index = self._modele_emb = self._mat_emb = None
        if not textes:
            return
        dense = self.backend_demande.startswith("multi") or self.backend_demande in ("embeddings", "dense", "faiss")
        if dense:
            try:
                from sentence_transformers import SentenceTransformer

                nom = reglage("EMBED_MODELE", "paraphrase-multilingual-MiniLM-L12-v2")
                self._modele_emb = SentenceTransformer(nom)
                self.dossier_index.mkdir(parents=True, exist_ok=True)
                cache = self.dossier_index / f"emb_{self._empreinte(textes)}.npy"
                if cache.exists():
                    self._mat_emb = np.load(cache)
                else:
                    self._mat_emb = np.asarray(self._modele_emb.encode(textes, normalize_embeddings=True), dtype="float32")
                    np.save(cache, self._mat_emb)
                    for ancien in self.dossier_index.glob("emb_*.npy"):
                        if ancien != cache:
                            ancien.unlink(missing_ok=True)
                self.backend, self.info_backend = "multilingue", f"RAG vectoriel ({nom})"
                try:
                    import faiss

                    self._index = faiss.IndexFlatIP(self._mat_emb.shape[1])
                    self._index.add(np.ascontiguousarray(self._mat_emb))
                    self.info_backend += " + FAISS"
                except ImportError:
                    self.info_backend += " + similarité cosinus"
                return
            except Exception as e:
                self.info_backend = f"TF-IDF (embeddings indisponibles : {type(e).__name__})"
        self._indexer_tfidf(textes)

    # ------------------------------------------------------------------ recherche
    @property
    def seuil(self) -> float:
        if self._seuil_force:
            return float(self._seuil_force)
        fichier = Path(reglage("RAG_SEUIL_FICHIER", "rag_seuil.json"))
        if fichier.exists():
            try:
                d = json.loads(fichier.read_text(encoding="utf-8"))
                if d.get("backend") == self.backend:
                    return float(d["seuil"])
            except (ValueError, KeyError):
                pass
        return 0.32 if self.backend == "multilingue" else 0.20  # similarité cosinus, à calibrer avec evaluer_rag.py

    def scores(self, question: str) -> np.ndarray:
        if not self.passages:
            return np.zeros(0)
        if self.backend != "multilingue" or self._mat_emb is None:
            return self._scores_tfidf(question) if self._mat_mots is not None else np.zeros(len(self.passages))
        q = np.asarray(self._modele_emb.encode([question], normalize_embeddings=True), dtype="float32")
        if self._index is not None:
            s, i = self._index.search(q, len(self.passages))
            dense = np.zeros(len(self.passages), dtype=np.float32)
            dense[i[0]] = s[0]
            return dense
        return (self._mat_emb @ q[0]).astype(np.float32)

    def chercher(self, question: str, k: int = 3) -> list:
        s = self.scores(question)
        k = min(k, len(s))
        if self.backend == "multilingue" and k > 1:
            ordre = self._mmr(s, k)
        else:
            ordre = np.argsort(-s)[:k]
        return [{**self.passages[i], "score": round(float(s[i]), 4)} for i in ordre]

    def _mmr(self, scores: np.ndarray, k: int, lambda_=0.7) -> list:
        """Maximal Marginal Relevance : les k passages utiles sans trop de doublons."""
        candidats = list(np.argsort(-scores)[: min(24, len(scores))])
        choisis = [candidats.pop(0)]
        while candidats and len(choisis) < k:
            meilleur, note = candidats[0], -1e9
            for i in candidats:
                redondance = 0.0
                if self._mat_emb is not None:
                    redondance = max(float(self._mat_emb[i] @ self._mat_emb[j]) for j in choisis)
                mmr = lambda_ * float(scores[i]) - (1 - lambda_) * redondance
                if mmr > note:
                    meilleur, note = i, mmr
            choisis.append(meilleur)
            candidats.remove(meilleur)
        return choisis

    # ------------------------------------------------------------------ réponse
    @staticmethod
    def _source(p: dict) -> dict:
        extrait = p["texte"] if len(p["texte"]) <= 300 else p["texte"][:297] + "..."
        return {"id": p["id"], "titre": p["titre"], "score": p["score"], "extrait": extrait}

    @staticmethod
    def _reponse_extractive(p: dict, question: str = "") -> str:
        if p["type"] == "fiche":
            txt = f"« {p['mot_en']} » : {p['mot_fr'] or 'traduction française non renseignée'}"
            if p["mot_ar"]:
                txt += f" / {p['mot_ar']}"
            txt += "."
            if p["definition"]:
                txt += f" {p['definition']}"
            txt += " Fiche validée par un expert." if p["valide"] else " Fiche non encore validée par un expert : à vérifier."
            txt += " [" + p["id"] + "]"
            return txt
        return Assistant._meilleur_paragraphe(p["texte"], question) + " [" + p["id"] + "]"

    @staticmethod
    def _meilleur_paragraphe(texte: str, question: str) -> str:
        """Dans un passage de plusieurs paragraphes, garde celui qui partage le plus de mots avec la question."""
        def mots(t):
            t = unicodedata.normalize("NFD", t.lower())
            return {m for m in re.findall(r"\w+", "".join(c for c in t if unicodedata.category(c) != "Mn")) if len(m) > 3}
        paras = [x.strip() for x in texte.split("\n") if x.strip() and not x.lstrip().startswith("#")]
        if len(paras) < 2 or not question:
            return texte
        q = mots(question)
        notes = [len(q & mots(x)) for x in paras]
        return paras[notes.index(max(notes))] if max(notes) > 0 else texte

    def _appeler_llm(self, question: str, contexte: list):
        """Retourne (texte, nom_du_llm) ou lève une exception."""
        extraits = "\n".join(f"[{p['id']}] {p['texte']}" for p in contexte)
        messages = [{"role": "system", "content": CONSIGNE},
                    {"role": "user", "content": f"Extraits :\n{extraits}\n\nQuestion : {question}"}]
        if self.llm == "ollama":
            url = (reglage("OLLAMA_URL", "http://localhost:11434") or "").rstrip("/") + "/api/chat"
            corps = {"model": reglage("OLLAMA_MODELE", "llama3.2:3b"), "messages": messages, "stream": False,
                     "options": {"temperature": 0}}
            rep = _post_json(url, corps, {}, 120)
            return rep["message"]["content"].strip(), "ollama"
        if self.llm == "groq":
            cle = reglage("GROQ_CLE") or os.environ.get("GROQ_API_KEY")
            if not cle:
                raise RuntimeError("clé Groq absente (SIGNLANGAGE_GROQ_CLE ou GROQ_API_KEY)")
            corps = {"model": reglage("GROQ_MODELE", "llama-3.1-8b-instant"), "messages": messages, "temperature": 0}
            rep = _post_json("https://api.groq.com/openai/v1/chat/completions", corps, {"Authorization": f"Bearer {cle}"}, 30)
            return rep["choices"][0]["message"]["content"].strip(), "groq"
        raise RuntimeError("LLM inconnu")

    def repondre(self, question: str) -> dict:
        question = (question or "").strip()
        trouves = self.chercher(question, 3) if question else []
        utiles = [p for p in trouves if p["score"] >= self.seuil]
        base = {"question": question, "llm_demande": self.llm, "backend": self.backend, "seuil": self.seuil}
        if not utiles:
            return {**base, "reponse": MESSAGE_ABSTENTION, "abstention": True, "sources": [self._source(p) for p in trouves],
                    "llm": "aucun", "fidele": None, "avertissement": None}
        avertissement, llm_utilise, fidele, texte = None, "aucun", None, None
        if self.llm in ("ollama", "groq"):
            try:
                brut, llm_utilise = self._appeler_llm(question, utiles)
                cites = set(re.findall(r"\[([^\[\]]+)\]", brut))
                ids = {p["id"] for p in utiles}
                if brut.lower().startswith("je ne sais pas"):
                    return {**base, "reponse": MESSAGE_ABSTENTION, "abstention": True, "sources": [self._source(p) for p in utiles],
                            "llm": llm_utilise, "fidele": True, "avertissement": None}
                fidele = bool(cites) and cites <= ids
                if fidele:
                    texte = brut
                else:
                    avertissement = "La réponse du LLM ne citait pas correctement les sources : réponse directe des fiches affichée."
                    llm_utilise = "aucun"
            except Exception as e:  # LLM absent, quota, délai dépassé... : l'assistant reste utilisable
                avertissement = f"LLM {self.llm} indisponible ({type(e).__name__}) : réponse directe des fiches affichée."
                llm_utilise = "aucun"
        if texte is None:
            texte = self._reponse_extractive(utiles[0], question)
        return {**base, "reponse": texte, "abstention": False, "sources": [self._source(p) for p in utiles],
                "llm": llm_utilise, "fidele": fidele, "avertissement": avertissement}


def _post_json(url: str, corps: dict, en_tetes: dict, delai: int) -> dict:
    req = urllib.request.Request(url, data=json.dumps(corps).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **en_tetes})
    with urllib.request.urlopen(req, timeout=delai) as r:
        return json.loads(r.read().decode())
