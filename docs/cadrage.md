\# Cadrage du projet — Plateforme éducative d'aide à la décision



\## 1. Problème



Prévoir la \*\*volatilité réalisée\*\* du S\&P 500 à J+1, et proposer une allocation de portefeuille cohérente avec le profil de risque.



\*\*Ce que le projet N'EST PAS :\*\*

\- Pas un prédicteur de direction de prix.

\- Pas un conseil en investissement.

\- Pas un système de trading algorithmique.



\*\*Pourquoi la volatilité ?\*\* Elle est \*\*nettement plus prévisible\*\* que la direction des prix (persistance, clustering de volatilité, effet GARCH). C'est un choix rationnel pour un projet MLOps en finance.



\## 2. Métrique et critère de succès



| Élément | Valeur |

|---|---|

| \*\*Métrique principale\*\* | RMSE (\*Root Mean Squared Error\*) |

| \*\*Cible\*\* | `^GSPC\_realized\_vol.shift(-1)` (annualisée 21j × √252) |

| \*\*Critère de succès\*\* | \*\*RMSE holdout < RMSE persistence (0.0130)\*\* |

| \*\*Critère bonus\*\* | RMSE holdout < RMSE GARCH annualisé (0.0278) |



\*\*Persistence\*\* = baseline naïve « la volatilité de demain = celle d'aujourd'hui ». C'est la référence honnête, non triviale, que tout modèle doit battre pour prétendre apporter de la valeur.



\## 3. Protocole d'évaluation



| Aspect | Choix |

|---|---|

| \*\*Split\*\* | Temporel strict 80/20 (aucun `train\_test\_split` aléatoire) |

| \*\*Embargo\*\* | 5 jours entre train et test (dans `params.yaml`) |

| \*\*Cross-validation\*\* | `TimeSeriesSplit(n\_splits=5)` pour la sélection de modèle |

| \*\*Holdout\*\* | Derniers 20 % des dates — \*\*jamais vu par AutoML\*\* |

| \*\*Baselines\*\* | Persistence, constante, GARCH(1,1), HAR-OLS |

| \*\*Pas de leakage\*\* | Toutes les features sont connues à t ; cible à t+1 |



Le holdout final n'est utilisé \*\*qu'une fois\*\*, pour la métrique rapportée. Toute sélection de modèle utilise `train\_val` uniquement.



\## 4. Décisions de périmètre



| Décision | Raison |

|---|---|

| \*\*Sentiment GDELT abandonné\*\* | Collecte historique n'a jamais fonctionné (100 % de 0.0) ; retiré plutôt que fabriqué |

| \*\*HAR-X préféré à FLAML\*\* | FLAML (0.0167) bat HAR-OLS mais perd contre HAR-X (0.0122). Modèle linéaire interprétable, robuste, conforme à la littérature |

| \*\*GARCH conservé comme baseline\*\* | Référence académique incontournable ; correctement annualisé (bug corrigé : 0.135 → 0.028) |

| \*\*Allocation Markowitz conservée\*\* | Pour la démo (hors scope modèle vol) ; améliorations (HRP, Ledoit-Wolf) en backlog |



\## 5. Architecture MLOps (socle commun)



| Brique | Statut | Outil |

|---|---|---|

| Environnement reproductible | ✅ | venv + `requirements.lock.txt` |

| Versionnement données | ✅ | DVC (`data/raw`, `data/processed`) |

| Pipeline rejouable | ✅ | `dvc.yaml` |

| Expériences tracées | ✅ | MLflow (sqlite, 92 runs + nouveaux) |

| Modèle registré | ✅ | `finance-vol-forecast`, alias `@champion` |

| AutoML référence | ✅ | FLAML (`extra\_tree`) |

| Explicabilité | ✅ | Coefficients OLS + anciens SHAP conservés |

| Conteneurisation | ✅ | Docker + Docker Compose |

| API sécurisée | ✅ | FastAPI + Pydantic + X-API-Key |

| Tests | ✅ | 7 pytest (santé, sécurité, prédiction, robustesse) |

| Interface | ✅ | Streamlit (3 onglets) |

| Surveillance dérive | ⚠️ | Evidently (à automatiser en Phase 4) |

| Champion/challenger | ⚠️ | À mettre en place (Phase 4) |

| Déploiement en ligne | ⚠️ | À faire (Hugging Face Spaces, Phase 4) |



\## 6. Conformité



\- \*\*Loi 09-08 (Maroc)\*\* : aucune donnée personnelle traitée.

\- \*\*Mention « Outil éducatif »\*\* : présente dans l'interface, le README, la fiche modèle.

\- \*\*Secrets\*\* : chargés via `.env` (gitignored), jamais en clair dans le code.



\## 7. Risques identifiés



| Risque | Mitigation |

|---|---|

| Changement de régime non détecté | Monitoring de dérive + réentraînement planifié |

| Sur-confiance dans le modèle | Baseline persistence toujours affichée |

| Mauvais usage par l'utilisateur | Avertissements visibles + interface grand public |

| Fuite de données | Tests unitaires anti-leakage (Phase 1) |



\## 8. Références



\- Corsi, F. (2009). \*A Simple Approximate Long-Memory Model of Realized Volatility\*. Journal of Financial Econometrics.

\- Byeongchan, S. (2019). \*HAR with exogenous covariates\*.

\- Documentation MLflow 3.x, DVC 3.x, FastAPI, Evidently.

