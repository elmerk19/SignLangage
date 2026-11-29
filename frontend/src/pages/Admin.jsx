import { useState } from "react";
import { api } from "../api.js";
import { useAuth } from "../auth.jsx";
import { useCharge } from "../hooks.js";
import { Chargement, Erreur } from "../components/Commun.jsx";

export default function Admin() {
  const s = useCharge(() => api.statistiques(), []);
  const u = useCharge(() => api.utilisateurs(), []);
  const h = useCharge(() => api.historiqueTous(), []);
  const { utilisateur } = useAuth();
  const [erreur, setErreur] = useState(null);

  async function role(id, r) {
    setErreur(null);
    try {
      await api.changerRole(id, r);
      u.recharger();
    } catch (e) {
      setErreur(e);
    }
  }
  const d = s.donnees;
  return (
    <section>
      <h1>Administration</h1>
      {s.chargement && <Chargement />}
      <Erreur erreur={s.erreur} />
      {d && (
        <>
          <div className="stats">
            <div className="stat"><b>{d.reconnaissances.total}</b><span>reconnaissances</span></div>
            <div className="stat"><b>{Math.round(d.reconnaissances.confiance_moyenne * 100)} %</b><span>confiance moyenne</span></div>
            <div className="stat"><b>{d.assistant.questions}</b><span>questions assistant</span></div>
            <div className="stat"><b>{d.assistant.abstentions}</b><span>abstentions</span></div>
            <div className="stat"><b>{Math.round(d.apprentissage.taux_reussite * 100)} %</b><span>réussite apprentissage</span></div>
          </div>
          <div className="grille-2">
            <div className="carte">
              <h2>Statuts des reconnaissances</h2>
              <Barres donnees={Object.entries(d.reconnaissances.par_statut)} />
              <h2>Mots reconnus le plus souvent</h2>
              <Barres donnees={d.reconnaissances.mots_les_plus_testes.map((m) => [m.mot, m.n])} />
            </div>
            <div className="carte">
              <h2>Par jour</h2>
              <Barres donnees={d.reconnaissances.par_jour.map((j) => [j.jour, j.n])} />
              <h2>Contributions</h2>
              <Barres donnees={Object.entries(d.contributions)} />
              <h2>Utilisateurs</h2>
              <Barres donnees={Object.entries(d.utilisateurs)} />
            </div>
          </div>
        </>
      )}

      <h2>Utilisateurs</h2>
      <Erreur erreur={erreur} />
      {u.donnees && (
        <div className="tableau"><table>
          <thead><tr><th>Pseudo</th><th>E-mail</th><th>Rôle</th></tr></thead>
          <tbody>{u.donnees.map((x) => (
            <tr key={x.id}><td>{x.pseudo}</td><td>{x.email}</td><td>
              <select value={x.role} onChange={(e) => role(x.id, e.target.value)} aria-label={"Rôle de " + x.pseudo} disabled={x.id === utilisateur.id}>
                <option value="apprenant">apprenant</option><option value="enseignant">enseignant</option><option value="admin">admin</option>
              </select>
            </td></tr>
          ))}</tbody>
        </table></div>
      )}

      <h2>Dernières reconnaissances (tous les utilisateurs)</h2>
      {h.donnees && (
        <div className="tableau"><table>
          <thead><tr><th>Date</th><th>Mot</th><th>Confiance</th><th>Statut</th><th>Modèle</th></tr></thead>
          <tbody>{h.donnees.map((x) => <tr key={x.id}><td>{x.date.slice(0, 16)}</td><td>{x.mot}</td><td>{Math.round(x.confiance * 100)} %</td><td>{x.statut}</td><td>{x.modele}</td></tr>)}</tbody>
        </table></div>
      )}
    </section>
  );
}

function Barres({ donnees }) {
  if (!donnees.length) return <p className="petit muet">Pas encore de données.</p>;
  const max = Math.max(...donnees.map(([, n]) => n), 1);
  return (
    <ul className="barres">
      {donnees.map(([nom, n]) => (
        <li key={nom}><span className="nom">{nom}</span><span className="barre"><i style={{ width: (100 * n) / max + "%" }} /></span><span className="num">{n}</span></li>
      ))}
    </ul>
  );
}
