"""SIGNLangage : base de données SQLite et réglages.

Les réglages se donnent par variables d'environnement SIGNLANGAGE_<NOM>
(les anciens noms SIGNLETTER_<NOM> fonctionnent encore). Voir api.py pour la liste.
"""
import csv
import os
import sqlite3
from datetime import datetime
from pathlib import Path

ROLES = ("apprenant", "enseignant", "admin")


def reglage(nom: str, defaut=None):
    return os.environ.get("SIGNLANGAGE_" + nom, os.environ.get("SIGNLETTER_" + nom, defaut))


def maintenant() -> str:
    return datetime.now().isoformat(timespec="seconds")


def connexion() -> sqlite3.Connection:
    c = sqlite3.connect(reglage("BASE", "signlangage.db"))
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    return c


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pseudo TEXT NOT NULL UNIQUE,
    email TEXT NOT NULL UNIQUE,
    hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'apprenant' CHECK (role IN ('apprenant', 'enseignant', 'admin')),
    cree TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS historique (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,   -- NULL = visiteur (anonyme)
    date TEXT NOT NULL, fichier TEXT, mot TEXT, fr TEXT, ar TEXT,
    confiance REAL, statut TEXT, modele TEXT
);
CREATE TABLE IF NOT EXISTS signes (
    mot_en TEXT PRIMARY KEY,
    mot_fr TEXT DEFAULT '', mot_ar TEXT DEFAULT '', definition_fr TEXT DEFAULT '',
    categorie TEXT DEFAULT 'general', niveau TEXT DEFAULT 'debutant',
    langue TEXT DEFAULT 'ASL', statut TEXT DEFAULT 'a_valider' CHECK (statut IN ('a_valider', 'valide')),
    source TEXT DEFAULT '', note TEXT DEFAULT '',
    dans_modele INTEGER DEFAULT 0   -- 1 = le modèle sait reconnaître ce signe
);
CREATE TABLE IF NOT EXISTS signe_videos (
    mot_en TEXT NOT NULL REFERENCES signes(mot_en) ON DELETE CASCADE,
    video TEXT NOT NULL, chemin TEXT NOT NULL,
    PRIMARY KEY (mot_en, video)
);
CREATE TABLE IF NOT EXISTS contributions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    auteur_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    mot_en TEXT NOT NULL, mot_fr TEXT DEFAULT '', mot_ar TEXT DEFAULT '', definition_fr TEXT DEFAULT '',
    note TEXT DEFAULT '', fichier_video TEXT,
    statut TEXT NOT NULL DEFAULT 'en_attente' CHECK (statut IN ('en_attente', 'validee', 'rejetee')),
    validateur_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    motif TEXT DEFAULT '', date TEXT NOT NULL, date_decision TEXT
);
CREATE TABLE IF NOT EXISTS progression (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    mot_en TEXT NOT NULL,
    boite INTEGER NOT NULL DEFAULT 1, bonnes INTEGER NOT NULL DEFAULT 0, mauvaises INTEGER NOT NULL DEFAULT 0,
    prochaine TEXT, derniere TEXT,
    PRIMARY KEY (user_id, mot_en)
);
CREATE TABLE IF NOT EXISTS tentatives (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
    date TEXT NOT NULL, type TEXT NOT NULL, mot_en TEXT, correct INTEGER, score REAL
);
CREATE TABLE IF NOT EXISTS quiz_questions (
    id TEXT PRIMARY KEY, mot_en TEXT NOT NULL, options TEXT NOT NULL, cree TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS questions_assistant (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    date TEXT NOT NULL, question TEXT, abstention INTEGER, sources TEXT, llm TEXT, fidele INTEGER
);
"""


def init_db():
    with connexion() as c:
        c.executescript(SCHEMA)


def charger_signes(fichier_fiches, dossier_wlasl, mots_modele=(), videos_par_mot: int = 3):
    """Charge fiches.csv dans la table `signes` et associe des vidéos de référence (labels.csv).
    Une fiche déjà marquée « valide » n'est jamais écrasée par le fichier CSV."""
    mots_modele = set(mots_modele)
    chemin = Path(fichier_fiches)
    lignes = []
    if chemin.exists():
        with open(chemin, encoding="utf-8-sig", newline="") as f:
            lignes = list(csv.DictReader(f))
    with connexion() as c:
        for r in lignes:
            mot = (r.get("mot_en") or "").strip()
            if not mot:
                continue
            c.execute(
                """INSERT INTO signes (mot_en, mot_fr, mot_ar, definition_fr, categorie, niveau, langue, statut, source, note)
                   VALUES (?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(mot_en) DO UPDATE SET mot_fr=excluded.mot_fr, mot_ar=excluded.mot_ar,
                     definition_fr=excluded.definition_fr, categorie=excluded.categorie, niveau=excluded.niveau,
                     source=excluded.source, note=excluded.note
                   WHERE signes.statut != 'valide'""",
                (mot, r.get("mot_fr", ""), r.get("mot_ar", ""), r.get("definition_fr", ""),
                 r.get("categorie") or "general", r.get("niveau") or "debutant", r.get("langue") or "ASL",
                 r.get("statut") if r.get("statut") in ("a_valider", "valide") else "a_valider",
                 r.get("source", ""), r.get("note", "")))
        c.execute("UPDATE signes SET dans_modele = 0")
        for m in mots_modele:
            c.execute("INSERT OR IGNORE INTO signes (mot_en) VALUES (?)", (m,))
            c.execute("UPDATE signes SET dans_modele = 1 WHERE mot_en = ?", (m,))
        # vidéos de référence : quelques vidéos par mot, prises dans labels.csv
        labels = Path(dossier_wlasl) / "labels.csv"
        if labels.exists():
            connus = {r["mot_en"] for r in c.execute("SELECT mot_en FROM signes")}
            compte = {}
            with open(labels, encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    mot = r["mot"]
                    if mot in connus and compte.get(mot, 0) < videos_par_mot and (Path(dossier_wlasl) / r["chemin"]).exists():
                        c.execute("INSERT OR IGNORE INTO signe_videos (mot_en, video, chemin) VALUES (?,?,?)",
                                  (mot, r["video"], r["chemin"]))
                        compte[mot] = compte.get(mot, 0) + 1
