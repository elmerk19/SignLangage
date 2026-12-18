import { NavLink, Route, Routes, Navigate, useLocation } from "react-router-dom";
import { useAuth } from "./auth.jsx";
import Reconnaitre from "./pages/Reconnaitre.jsx";
import Dictionnaire from "./pages/Dictionnaire.jsx";
import Apprendre from "./pages/Apprendre.jsx";
import Assistant from "./pages/Assistant.jsx";
import Contributions from "./pages/Contributions.jsx";
import Admin from "./pages/Admin.jsx";
import Connexion from "./pages/Connexion.jsx";
import Icone from "./components/Icones.jsx";

function Protege({ role, children }) {
  const { utilisateur, pret, estEnseignant, estAdmin } = useAuth();
  const lieu = useLocation();
  if (!pret) return <p className="muet">Chargement…</p>;
  if (!utilisateur) return <Navigate to="/connexion" state={{ de: lieu.pathname }} replace />;
  if (role === "admin" && !estAdmin) return <p className="alerte alerte-rouge">Réservé aux administrateurs.</p>;
  if (role === "enseignant" && !estEnseignant) return <p className="alerte alerte-rouge">Réservé aux enseignants.</p>;
  return children;
}

export default function App() {
  const { utilisateur, sortir, estAdmin } = useAuth();
  const lien = ({ isActive }) => (isActive ? "actif" : "");
  return (
    <>
      <a className="saut" href="#contenu">Aller au contenu</a>
      <header className="entete">
        <div className="conteneur entete-in">
          <NavLink to="/" className="logo" aria-label="SIGNLangage, accueil">
            <span className="logo-marque"><Icone nom="main" taille={20} /></span>
            <span>SIGN<b>Langage</b></span>
          </NavLink>
          <nav aria-label="Navigation principale" className="menu">
            <NavLink to="/" end className={lien}><Icone nom="camera" /><span>Reconnaître</span></NavLink>
            <NavLink to="/dictionnaire" className={lien}><Icone nom="livre" /><span>Dictionnaire</span></NavLink>
            <NavLink to="/apprendre" className={lien}><Icone nom="cap" /><span>Apprendre</span></NavLink>
            <NavLink to="/assistant" className={lien}><Icone nom="bulle" /><span>Assistant</span></NavLink>
            <NavLink to="/contributions" className={lien}><Icone nom="equipe" /><span>Contribuer</span></NavLink>
            {estAdmin && <NavLink to="/admin" className={lien}><Icone nom="bouclier" /><span>Admin</span></NavLink>}
          </nav>
          <div className="compte">
            {utilisateur ? (
              <>
                <span className="compte-nom"><Icone nom="utilisateur" taille={18} /> {utilisateur.pseudo}<small>{utilisateur.role}</small></span>
                <button className="btn btn-sec btn-petit" onClick={sortir}>Quitter</button>
              </>
            ) : (
              <NavLink to="/connexion" className="btn btn-petit">Connexion</NavLink>
            )}
          </div>
        </div>
      </header>

      <main className="conteneur" id="contenu">
        <Routes>
          <Route path="/" element={<Reconnaitre />} />
          <Route path="/dictionnaire" element={<Dictionnaire />} />
          <Route path="/apprendre" element={<Apprendre />} />
          <Route path="/assistant" element={<Assistant />} />
          <Route path="/contributions" element={<Protege><Contributions /></Protege>} />
          <Route path="/admin" element={<Protege role="admin"><Admin /></Protege>} />
          <Route path="/connexion" element={<Connexion />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>

      <footer className="pied">
        <div className="conteneur petit muet">
          SIGNLangage reconnaît des signes isolés de la langue des signes américaine (ASL), selon le modèle entraîné.
          Ce n'est pas la langue des signes marocaine. Les résultats sont indicatifs. Projet de fin d'année, EMSI Casablanca.
        </div>
      </footer>
    </>
  );
}
