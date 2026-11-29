import { createContext, useContext, useEffect, useState, useCallback } from "react";
import { api, definirJeton, aUnJeton } from "./api.js";

const Ctx = createContext(null);
export const useAuth = () => useContext(Ctx);

export function AuthProvider({ children }) {
  const [utilisateur, setUtilisateur] = useState(null);
  const [pret, setPret] = useState(!aUnJeton());

  useEffect(() => {
    if (!aUnJeton()) return;
    api
      .moi()
      .then(setUtilisateur)
      .catch(() => definirJeton(null))
      .finally(() => setPret(true));
  }, []);

  const entrer = useCallback((reponse) => {
    definirJeton(reponse.access_token);
    setUtilisateur(reponse.utilisateur);
  }, []);
  const sortir = useCallback(() => {
    definirJeton(null);
    setUtilisateur(null);
  }, []);

  const role = utilisateur?.role;
  return (
    <Ctx.Provider value={{ utilisateur, pret, entrer, sortir, estEnseignant: role === "enseignant" || role === "admin", estAdmin: role === "admin" }}>
      {children}
    </Ctx.Provider>
  );
}
