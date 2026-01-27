# Dossier `sweeps`

Ce dossier regroupe l’ensemble des **configurations et scripts nécessaires pour lancer des tests et entraînements automatiques avec Weights & Biases (W&B)**.

## Rôle du dossier

- Le sous-dossier `yaml/` contient **tous les fichiers de configuration** utilisés pour les sweeps W&B (hyperparamètres, modèles, tâches, etc.).
- Les fichiers **Python** à la racine sont les **scripts à exécuter** pour lancer les sweeps et les entraînements associés sur Weights & Biases.

## Organisation

### Dossier `yaml/`

Contient les fichiers `.yaml` décrivant les configurations des modèles testés (CNN, CNN attention, ResNet, HuBERT, VGG-RNN, etc.), ainsi que certaines configurations optimisées (`*_best.yaml`).

### Scripts Python

Les fichiers `model_*.py` et `wandb_sweep_*.py` sont les scripts utilisés pour :

- Charger les configurations YAML
- Lancer les sweeps W&B
- Exécuter les entraînements et collecter les résultats sur la plateforme Weights & Biases

Ce sont **ces scripts Python qui doivent être lancés** pour exécuter les expériences.

## Remarque

Les fichiers YAML ne sont pas exécutés directement : ils sont toujours utilisés via les scripts Python associés afin d’assurer la reproductibilité et le suivi des expériences sur W&B.
