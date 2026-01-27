# Dossier `tests`

Ce dossier regroupe des **tests exploratoires et expérimentaux**, principalement sous forme de **Jupyter Notebooks**, utilisés durant le développement du projet.

## Objectif du dossier

- Tester et analyser le **dataset**
- Expérimenter différentes étapes de la **pipeline** (prétraitement, normalisation, entraînement, validation, callbacks, etc.)
- Explorer et valider des idées avant leur intégration dans la pipeline finale

## Contenu

- Les fichiers `.ipynb` contiennent des **essais, analyses et prototypes** liés au traitement des données ECG et à l’entraînement des modèles.
- `utils.py` regroupe des fonctions utilitaires utilisées dans certains notebooks.
- `wandb_sweep.py` correspond à une **première version** des scripts de génération d’expériences avec Weights & Biases.

## Remarque importante

La logique présente dans `wandb_sweep.py` et certains notebooks a été **remplacée par la pipeline finale** mise en place dans le dossier `sweeps/`.

Ce dossier est conservé à titre de **référence, exploration et traçabilité du développement**, mais n’est pas utilisé directement pour les entraînements finaux.
