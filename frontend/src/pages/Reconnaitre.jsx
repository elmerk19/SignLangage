import { useState } from "react";
import { api } from "../api.js";
import { useAuth } from "../auth.jsx";
import { useCharge } from "../hooks.js";
import ChoixVideo from "../components/ChoixVideo.jsx";
import { Erreur, Statut, Pourcent, Mot } from "../components/Commun.jsx";
import Icone from "../components/Icones.jsx";

export function ResultatReconnaissance({ res }) {
  const [premier, ...reste] = res.predictions;
  return (
    <div className={"resultat resultat-" + res.statut} aria-live="polite">
      <div className="ligne resultat-tete">
        <Statut statut={res.statut} />
        <span className="petit muet">{res.duree_ms} ms</span>
      </div>
      <p className="resultat-message">{res.message}</p>

      {res.traduction_affichable ? (
        <>
          <div className="grand-mot">
            <Mot s={premier} />
          </div>
          <div className="jauge" role="img" aria-label={"Confiance " + Math.round(premier.confiance * 100) + " pour cent"}>
            <div className="jauge-barre"><i style={{ width: Math.round(premier.confiance * 100) + "%" }} /></div>
            <span className="num">{Math.round(premier.confiance * 100)} %</span>
          </div>
          {reste.length > 0 && <Pistes titre="Autres possibilités" liste={res.pistes} />}
        </>
      ) : (
        res.statut === "incertain" && <Pistes titre="Pistes (le modèle n'est pas sûr, ce ne sont pas des réponses)" liste={res.pistes} />
      )}

      <details>
        <summary>Détails techniques</summary>
        <ul className="petit">
          <li>Score : {res.score} (seuil {res.seuil}{res.calibre ? ", calibré" : ", non calibré"})</li>
          <li>Mains visibles : gauche {Math.round(res.taux_main_gauche * 100)} %, droite {Math.round(res.taux_main_droite * 100)} %</li>
        </ul>
      </details>
    </div>
  );
}

function Pistes({ titre, liste }) {
  if (!liste || !liste.length) return null;
  return (
    <div>
      <p className="petit muet">{titre}</p>
      <ul className="liste-simple">
        {liste.map((p) => (
          <li key={p.mot}><Mot s={p} /> <span className="muet">— <Pourcent valeur={p.confiance} /></span></li>
        ))}
      </ul>
    </div>
  );
}

export default function Reconnaitre() {
  const { utilisateur } = useAuth();
  const [res, setRes] = useState(null);
  const [erreur, setErreur] = useState(null);
  const [occupe, setOccupe] = useState(false);
  const mots = useCharge(() => api.mots(), []);
  const hist = useCharge(() => (utilisateur ? api.historique() : Promise.resolve([])), [utilisateur?.id]);

  async function envoyer(fichier) {
    setOccupe(true);
    setErreur(null);
    setRes(null);
    try {
      setRes(await api.reconnaitre(fichier));
      if (utilisateur) hist.recharger();
    } catch (e) {
      setErreur(e);
    } finally {
      setOccupe(false);
    }
  }

  return (
    <>
    <section className="hero">
      <h1>Fais un signe, SIGNLangage te dit lequel</h1>
      <p className="lead">La caméra reste ouverte : le modèle propose un mot en continu. Tu peux aussi enregistrer un clip ou envoyer une vidéo.</p>
      <ol className="etapes" aria-label="Les trois étapes">
        <li><Icone nom="camera" taille={18} /> Caméra ou fichier</li>
        <li><Icone nom="main" taille={18} /> Analyse en continu ou à l'envoi</li>
        <li><Icone nom="ok" taille={18} /> Tu vois le résultat</li>
      </ol>
    </section>
    <div className="grille-2">
      <section>
        <ChoixVideo onFichier={envoyer} occupe={occupe} libelle="Reconnaître" onDirect={(r) => { setErreur(null); setRes(r); }} />
        <Erreur erreur={erreur} />
        {res && <ResultatReconnaissance res={res} />}
      </section>

      <aside>
        <div className="carte">
          <h2>Ce que le modèle connaît</h2>
          {mots.donnees && (
            <>
              <p className="petit muet">{mots.donnees.length} signes de l'ASL. Pour un autre signe, il doit répondre « incertain ».</p>
              <details>
                <summary>Voir la liste</summary>
                <p className="petit">{mots.donnees.map((m) => m.mot).join(", ")}</p>
              </details>
            </>
          )}
          <Erreur erreur={mots.erreur} />
        </div>

        <div className="carte">
          <h2>Mon historique</h2>
          {!utilisateur ? (
            <p className="petit muet">Connecte-toi pour garder la liste de tes reconnaissances.</p>
          ) : hist.donnees && hist.donnees.length ? (
            <>
              <ul className="liste-simple petit">
                {hist.donnees.slice(0, 8).map((h) => (
                  <li key={h.id}>{h.mot} <span className="muet">({Math.round(h.confiance * 100)} %, {h.statut}) · {h.date.slice(0, 10)}</span></li>
                ))}
              </ul>
              <button className="btn btn-sec btn-petit" onClick={() => api.effacerHistorique().then(hist.recharger)}>Effacer mon historique</button>
            </>
          ) : (
            <p className="petit muet">Rien pour l'instant.</p>
          )}
        </div>
      </aside>
    </div>
    </>
  );
}
