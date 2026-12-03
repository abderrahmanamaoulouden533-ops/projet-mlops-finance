# Plateforme educative d aide a la decision en risque de marche

**Module :** Deploiement d applications intelligentes (MLOps)
**Ecole :** EMSI - 5e annee IA & Data
**Nature :** outil educatif - ne constitue pas un conseil en investissement

## Environnement verifie

- Python : 3.12.10 (venv local `.venv/`)
- Dependances directes : `requirements.txt`
- Etat exact : `requirements.lock.txt`

## Structure

- `data/raw`, `data/processed` - versionnes par DVC, jamais par Git
- `src/` - code source (data, features, models, evaluation)
- `pipelines/` - points d entree DVC
- `tests/` - tests pytest
- `api/`, `app/`, `docker/` - service, interface, conteneurisation
- `docs/` - cadrage, fiche modele, monitoring

## Reproductibilite

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.lock.txt

## Nature du projet

Outil educatif. Ne predit pas la direction des prix. La volatilite est
plus previsible que la direction. Toute performance est calculee apres
frais et comparee a des references naives (GARCH, buy & hold).
