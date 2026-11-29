import { useState } from "react";
import { useNavigate, useLocation } from "react-router-dom";
import { api } from "../api.js";
import { useAuth } from "../auth.jsx";
import { Erreur } from "../components/Commun.jsx";

export default function Connexion() {
  const [mode, setMode] = useState("connexion");
  const [champs, setChamps] = useState({ pseudo: "", email: "", mdp: "" });
  const [erreur, setErreur] = useState(null);
  const [occupe, setOccupe] = useState(false);
  const { entrer } = useAuth();
  const nav = useNavigate();
  const lieu = useLocation();
  const maj = (k) => (e) => setChamps({ ...champs, [k]: e.target.value });

  async function soumettre(e) {
    e.preventDefault();
    setOccupe(true);
    setErreur(null);
    try {
      const rep = mode === "connexion" ? await api.connexion(champs.pseudo, champs.mdp) : await api.inscription(champs.pseudo, champs.email, champs.mdp);
      entrer(rep);
      nav(lieu.state?.de || "/", { replace: true });
    } catch (err) {
      setErreur(err);
    } finally {
      setOccupe(false);
    }
  }

  return (
    <section className="etroit">
      <h1>{mode === "connexion" ? "Connexion" : "Créer un compte"}</h1>
      <p className="muet">Sans compte, tu peux reconnaître des signes, parcourir le dictionnaire, faire un quiz et poser des questions. Un compte garde ta progression.</p>
      <form onSubmit={soumettre} className="bloc">
        <label className="champ"><span>{mode === "connexion" ? "Pseudo ou e-mail" : "Pseudo"}</span>
          <input id="pseudo" value={champs.pseudo} onChange={maj("pseudo")} required autoComplete="username" />
        </label>
        {mode === "inscription" && (
          <label className="champ"><span>E-mail</span>
            <input id="email" type="email" value={champs.email} onChange={maj("email")} required autoComplete="email" />
          </label>
        )}
        <label className="champ"><span>Mot de passe</span>
          <input id="mdp" type="password" value={champs.mdp} onChange={maj("mdp")} required autoComplete={mode === "connexion" ? "current-password" : "new-password"} />
        </label>
        <Erreur erreur={erreur} />
        <button className="btn" disabled={occupe}>{mode === "connexion" ? "Se connecter" : "Créer mon compte"}</button>
      </form>
      <p className="petit">
        {mode === "connexion" ? "Pas encore de compte ? " : "Déjà un compte ? "}
        <button className="lien" onClick={() => { setMode(mode === "connexion" ? "inscription" : "connexion"); setErreur(null); }}>
          {mode === "connexion" ? "Créer un compte" : "Se connecter"}
        </button>
      </p>
      {mode === "inscription" && <p className="petit muet">Les comptes créés ici sont des comptes apprenant. Un administrateur peut te donner un autre rôle.</p>}
    </section>
  );
}
