# Fiche Modèle — VolatilityForecaster

## 1. Informations générales

| Champ | Valeur |
|---|---|
| **Nom du modèle** | VolatilityForecaster |
| **Type** | HAR-X (régression linéaire OLS, features HAR + VIX) |
| **Version @champion** | v2 (MLflow Registry `finance-vol-forecast`) |
| **Cible** | `^GSPC_realized_vol.shift(-1)` — volatilité réalisée annualisée 21 jours |
| **Horizon** | J+1 |
| **Date** | Décembre 2026 |
| **Auteur** | Étudiant EMSI, 5e année IA & Data |
| **Cas d'usage** | Aide à la décision éducative — gestion du risque, pas prédiction de rendement |

## 2. Données d'entraînement

- **Sources** : `yfinance` (prix OHLC), FRED (VIX, DGS10), `casased` (MASI).
- **Actifs** : `^GSPC`, `^FCHI`, `GC=F`, `CL=F`, `EURUSD=X`, `USDJPY=X`, `BTC-USD`, `ETH-USD`, `MASI`.
- **Période** : 2018-01-23 → 2026-12-04 (≈ 3238 jours ouvrés).
- **Prétraitement** : rendements logarithmiques, vol réalisée glissante 21j × √252, lags HAR (1, 5, 21), fusion macro par date.

## 3. Features du champion

| Feature | Description | Source |
|---|---|---|
| `RV_lag0` | Volatilité réalisée annualisée à t | calculée |
| `RV_lag5` | Moyenne 5j de RV21 | calculée |
| `RV_lag21` | Moyenne 21j de RV21 | calculée |
| `VIX` | Niveau du VIX à t | FRED |

**Aucune fuite temporelle** : toutes les features sont connues à la fin du jour t, la cible est le jour t+1.

## 4. Performance (holdout 80/20 temporel, sans leakage)

| Modèle | RMSE holdout | RMSE vs persistence |
|---|---|---|
| **HAR-X (champion)** | **0.0122** | **−6,2 %** |
| Persistence | 0.0130 | réf. |
| FLAML AutoML | 0.0167 | +28 % |
| GARCH(1,1) annualisé | 0.0278 | +114 % |
| Constante | 0.0758 | +483 % |

Le gain est **modeste mais réel** : il confirme la nature hautement persistante de la volatilité réalisée (littérature Corsi 2009, HAR standard).

## 5. Explicabilité

Modèle **linéaire**, donc coefficients directement interprétables (voir `models/champion/feature_schema.json`) :

| Feature | Coefficient |
|---|---|
| `RV_lag0` | +0.938 |
| `RV_lag5` | +0.080 |
| `RV_lag21` | −0.086 |
| `VIX` | +0.0007 |

Interprétation : la volatilité passée domine, le VIX apporte un signal complémentaire positif (VIX ↑ → vol future ↑). Les coefficients HAR alternent signes positifs/négatifs, ce qui est attendu (correction de tendance).

SHAP n'est plus utilisé (non pertinent pour un modèle linéaire à 4 features). Les anciens graphiques SHAP de la v1 FLAML restent dans `plots/` à titre historique.

## 6. Limites et biais

- **Persistance** : la cible est ultra-persistante. Un modèle complexe (FLAML) ne bat pas un modèle linéaire bien spécifié. C'est un résultat classique en finance empirique.
- **Non-stationnarité** : un changement de régime (krach, crise géopolitique) peut dégrader la performance. Surveillance de dérive obligatoire.
- **Sentiment GDELT abandonné** : la collecte historique n'a jamais fonctionné (100 % de 0.0 dans le dataset). Retiré du périmètre plutôt que fabriqué.
- **Pas de prédiction de direction** : le modèle prédit la volatilité, pas le signe du rendement futur.
- **Modèle linéaire** : ne capture pas les non-linéarités. Compromis assumé pour l'interprétabilité et la robustesse.
- **Période d'entraînement** : 2018–2026 inclut COVID (2020) et la remontée des taux (2022), mais peut ne pas représenter un futur régime inédit.

## 7. Conformité et éthique (Loi 09-08)

- **Données personnelles** : aucune. Uniquement des données de marché publiques.
- **Avertissement** : le modèle est un **outil éducatif**. Il ne fournit pas de conseil en investissement personnalisé.
- **Transparence** : métriques publiées, code source disponible, limites documentées.
- **Responsabilité** : l'utilisateur reste seul décideur. Aucune promesse de performance.

## 8. Surveillance (monitoring)

| Aspect | Implémentation |
|---|---|
| **Dérive des features** | Evidently — test KS sur chaque feature (seuil p < 0.05) |
| **Performance réelle** | À mettre en place : comparaison `prédiction vs RV réalisée` une fois connue |
| **Seuil d'alerte** | RMSE glissant 30j > 1.5 × RMSE holdout (0.0183) |
| **Réentraînement** | Si dérive détectée → relancer `scripts/train_champion.py`, promouvoir si RMSE < champion actuel |
| **Retour arrière** | Alias MLflow `@champion` → revenir à la version précédente en 1 commande |

## 9. Versioning

| Version | Modèle | RMSE holdout | Statut |
|---|---|---|---|
| v1 | FLAML `extra_tree` | 0.0579 (avec bug de features) | archivé |
| v2 | **HAR-X (HAR + VIX)** | **0.0122** | **@champion** |

Registre : `mlflow.db` (sqlite), modèle `finance-vol-forecast`, alias `@champion`.

## 10. Procédure de réentraînement

```powershell
# 1. Vérifier dérive
python src/models/monitor_drift.py

# 2. Réentraîner
python scripts/train_champion.py

# 3. Promouvoir si amélioration
# (train_champion.py promeut automatiquement, à conditionner sur RMSE)