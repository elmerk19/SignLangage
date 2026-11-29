// Toutes les requêtes vers l'API passent par ce fichier.
export const BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

let jeton = null;
try {
  jeton = localStorage.getItem("sl_jeton");
} catch {
  jeton = null;
}

export function definirJeton(t) {
  jeton = t;
  try {
    if (t) localStorage.setItem("sl_jeton", t);
    else localStorage.removeItem("sl_jeton");
  } catch {
    /* stockage indisponible : le jeton reste en mémoire */
  }
}
export const aUnJeton = () => !!jeton;

export class ErreurApi extends Error {
  constructor(statut, message) {
    super(message);
    this.statut = statut;
  }
}

const MESSAGES = {
  401: "Connecte-toi pour continuer.",
  403: "Tu n'as pas les droits pour cette action.",
  413: "Le fichier est trop gros (50 Mo maximum).",
  415: "Ce fichier n'est pas une vidéo reconnue (mp4, mov, webm ou avi).",
};

function texteErreur(statut, corps) {
  const d = corps && corps.detail;
  if (typeof d === "string") return d;
  if (Array.isArray(d) && d.length) return d.map((x) => x.msg).join(" ");
  return MESSAGES[statut] || `Erreur ${statut}.`;
}

export async function requete(chemin, { methode = "GET", json, formulaire, urlencode } = {}) {
  const entetes = {};
  if (jeton) entetes.Authorization = `Bearer ${jeton}`;
  let corps;
  if (json !== undefined) {
    entetes["Content-Type"] = "application/json";
    corps = JSON.stringify(json);
  } else if (formulaire) {
    corps = formulaire; // FormData : le navigateur ajoute l'en-tête lui-même
  } else if (urlencode) {
    entetes["Content-Type"] = "application/x-www-form-urlencoded";
    corps = new URLSearchParams(urlencode).toString();
  }
  let rep;
  try {
    rep = await fetch(BASE + chemin, { method: methode, headers: entetes, body: corps });
  } catch {
    throw new ErreurApi(0, "Impossible de joindre l'API. Vérifie qu'elle tourne sur " + BASE + ".");
  }
  if (rep.status === 204) return null;
  let donnees = null;
  try {
    donnees = await rep.json();
  } catch {
    /* pas de JSON */
  }
  if (!rep.ok) throw new ErreurApi(rep.status, texteErreur(rep.status, donnees));
  return donnees;
}

export const api = {
  sante: () => requete("/sante"),
  mots: () => requete("/mots"),
  reconnaitre: (fichier) => {
    const f = new FormData();
    f.append("video", fichier, fichier.name || "clip.webm");
    return requete("/reconnaitre", { methode: "POST", formulaire: f });
  },
  historique: () => requete("/historique?limite=30"),
  effacerHistorique: () => requete("/historique", { methode: "DELETE" }),
  assistant: (question) => requete("/assistant", { methode: "POST", json: { question } }),
  inscription: (pseudo, email, mot_de_passe) =>
    requete("/auth/register", { methode: "POST", json: { pseudo, email, mot_de_passe } }),
  connexion: (username, password) => requete("/auth/login", { methode: "POST", urlencode: { username, password } }),
  moi: () => requete("/moi"),
  supprimerCompte: () => requete("/moi", { methode: "DELETE" }),
  signes: (params) => requete("/signes?" + new URLSearchParams(params).toString()),
  categories: () => requete("/categories"),
  signe: (mot) => requete("/signes/" + encodeURIComponent(mot)),
  majSigne: (mot, donnees) => requete("/signes/" + encodeURIComponent(mot), { methode: "PATCH", json: donnees }),
  lecons: () => requete("/lecons"),
  lecon: (niveau, categorie) => requete(`/lecons/${encodeURIComponent(niveau)}/${encodeURIComponent(categorie)}`),
  quiz: (niveau) => requete("/quiz" + (niveau ? "?niveau=" + encodeURIComponent(niveau) : "")),
  repondreQuiz: (question_id, choix) => requete("/quiz/repondre", { methode: "POST", json: { question_id, choix } }),
  revision: () => requete("/revision?n=6"),
  progression: () => requete("/progression"),
  exercice: (mot_cible, fichier) => {
    const f = new FormData();
    f.append("mot_cible", mot_cible);
    f.append("video", fichier, fichier.name || "clip.webm");
    return requete("/exercice", { methode: "POST", formulaire: f });
  },
  contributions: (statut) => requete("/contributions" + (statut ? "?statut=" + statut : "")),
  proposer: (champs, fichier) => {
    const f = new FormData();
    Object.entries(champs).forEach(([k, v]) => f.append(k, v));
    if (fichier) f.append("video", fichier, fichier.name || "clip.webm");
    return requete("/contributions", { methode: "POST", formulaire: f });
  },
  decider: (id, statut, motif) => requete("/contributions/" + id, { methode: "PATCH", json: { statut, motif } }),
  utilisateurs: () => requete("/admin/utilisateurs"),
  changerRole: (id, role) => requete(`/admin/utilisateurs/${id}/role`, { methode: "PATCH", json: { role } }),
  statistiques: () => requete("/admin/statistiques"),
  historiqueTous: () => requete("/historique?tous=true&limite=50"),
};

// Une vidéo qui demande le jeton (contributions privées) : on la télécharge puis on en fait une URL locale.
export async function videoPrivee(chemin) {
  const rep = await fetch(BASE + chemin, { headers: jeton ? { Authorization: `Bearer ${jeton}` } : {} });
  if (!rep.ok) throw new ErreurApi(rep.status, "Vidéo indisponible.");
  return URL.createObjectURL(await rep.blob());
}
