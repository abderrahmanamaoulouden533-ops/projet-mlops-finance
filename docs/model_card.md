# Fiche Modèle (Model Card) - VolatilityForecaster

## 1. Informations générales
- **Nom du modèle :** VolatilityForecaster
- **Version en production :** Alias `champion` (MLflow Registry)
- **Type de modèle :** Random Forest Regressor (scikit-learn)
- **Date de création :** Décembre 2026
- **Auteur :** Étudiant EMSI (5e année IA & Data)
- **Cas d'usage :** Prédiction de la volatilité réalisée à J+1 du S&P 500 (outil éducatif d'aide à la décision).

## 2. Données d'entraînement
- **Sources :** `yfinance` (prix de clôture quotidiens).
- **Actifs utilisés :** Or (`GC=F`), EUR/USD (`EURUSD=X`), S&P 500 (`^GSPC`), Bitcoin (`BTC-USD`), Pétrole WTI (`CL=F`).
- **Période :** Janvier 2018 à Décembre 2026 (environ 3200 jours de bourse).
- **Prétraitement :** Rendements logarithmiques, forward-fill pour les jours fériés, volatilité glissante sur 21 jours.

## 3. Performance
- **Métrique principale :** RMSE (Root Mean Squared Error).
- **Résultat :** Le meilleur modèle a un RMSE de **0.0806**.
- **Référence naïve :** Comparé à une marche aléatoire (Random Walk), le modèle apporte une légère amélioration sur les périodes de stress.

## 4. Explicabilité (SHAP)
- Le modèle s'appuie majoritairement sur la volatilité passée du S&P 500 et du Bitcoin.
- Les rendements du pétrole et de l'or ont un impact plus modéré.
- Une analyse comparative entre les jours de forte volatilité et de faible volatilité a été réalisée (fichier `plots/shap_group_difference.csv`).

## 5. Limites et Biais
- **Non-stationnarité :** Les marchés financiers changent de régime. Un modèle entraîné sur 2018-2026 peut échouer lors d'un krach imprévu.
- **Données manquantes :** L'utilisation du forward-fill peut lisser excessivement la volatilité sur les actifs peu liquides.
- **Absence de variables macro (V1) :** Cette version n'intègre pas encore les taux de la Fed ni le VIX en temps réel.

## 6. Conformité et Éthique (Loi 09-08)
- **Données personnelles :** Aucune. Le modèle n'utilise que des données de marché publiques.
- **Avertissement :** Le modèle est un outil éducatif. Il ne fournit pas de conseil en investissement.
- **Surveillance :** Un script de détection de dérive (drift) est exécuté pour prévenir toute dégradation.

## 7. Surveillance (Monitoring)
- **Dérive des données :** Test de Kolmogorov-Smirnov sur les distributions des features.
- **Réentraînement :** Si la dérive dépasse un seuil critique (p-value < 0.05), une alerte est levée pour réentraîner le modèle.
