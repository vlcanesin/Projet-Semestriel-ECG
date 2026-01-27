# Dossier `training`

Le dossier `training` regroupe **le cœur de la logique d’entraînement du projet**. Il contient l’ensemble des composants nécessaires à la préparation des données, à l’entraînement des modèles, à la validation (simple ou croisée) et à l’intégration avec Weights & Biases.

## Organisation générale

- `models/` : contient l’ensemble des **architectures de modèles testées** au cours du projet.
- `sweeps/` : regroupe les **scripts et configurations W&B** pour les sweeps d’hyperparamètres (un README dédié est présent dans ce dossier).
- `tests/` : contient des **notebooks et tests exploratoires** (un README dédié est également présent).

Les fichiers Python à la racine du dossier mettent en place **toute la pipeline d’entraînement finale** utilisée dans le projet.

## Fichiers principaux

- `augmentation.py` : définit les **méthodes d’augmentation des signaux ECG** (bruit, décalage temporel, warping, masquage, etc.).
- `dataset.py` : implémente des **classes de Dataset PyTorch**, incluant la gestion des augmentations et la normalisation des signaux.
- `trainfuncs.py` : contient la **logique centrale d’entraînement**, de validation, de cross-validation, ainsi que les callbacks (early stopping, scheduler).
- `utils.py` : fonctions utilitaires partagées (normalisation, callbacks, helpers d’entraînement).
- `wandb.py` : gère l’**intégration complète avec Weights & Biases**, incluant l’entraînement simple ou avec cross-validation et le logging des métriques.

## Rôle du dossier

Ce dossier constitue la **pipeline finale et reproductible** du projet, utilisée pour :

- entraîner et évaluer les modèles ECG,
- comparer différentes architectures,
- lancer des expériences suivies sur Weights & Biases,
- assurer une séparation claire entre exploration, configuration et entraînement final.

Il s’agit de la partie centrale du projet d’apprentissage profond.
