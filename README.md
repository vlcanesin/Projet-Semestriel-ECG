# DeepECG4U – Analyse automatique du risque arythmique à partir d’ECG

## Contexte

Les maladies cardiovasculaires représentent l’une des principales causes de mortalité dans le monde. Parmi elles, certaines arythmies ventriculaires, comme la **Torsade de Pointes (TdP)**, peuvent entraîner des complications graves, notamment un arrêt cardiaque soudain. Ces arythmies sont souvent associées à un **allongement de l’intervalle QT** sur l’électrocardiogramme (ECG).

L’évaluation du risque arythmique repose actuellement sur l’expertise clinique, mais cette approche présente des limites : variabilité inter-patients, hétérogénéité des tracés ECG et absence d’outils d’aide à la décision spécifiques à la TdP.

Le projet **DeepECG4U** vise à développer des modèles d’intelligence artificielle capables de prédire le risque de prolongement de l’intervalle QT à partir de signaux ECG, en combinant **performance prédictive**, **robustesse** et **explicabilité clinique**.

## Objectifs

Le projet poursuit les objectifs suivants :

1. Mettre en place une **pipeline reproductible** pour l’analyse de signaux ECG issus du dataset **ECGDMMLD**.
2. Tester et comparer différentes **architectures de deep learning**, depuis des CNN 1D classiques jusqu’à des modèles résiduels, CNN avec attention multi-têtes et modèles pré-entraînés auto-supervisés (ECG-HuBERT).
3. Étudier l’impact des choix méthodologiques (prétraitement, équilibrage des classes, augmentation de données, fine-tuning, recherche d’hyperparamètres) sur les performances et la généralisation des modèles.

## Organisation du repository

```
├── README.md # Ce fichier
├── data # Jeux de données ECG originaux et transformés
├── data_aug.ipynb # Notebook d’exploration et d’implémentation de l’augmentation de données
├── metric.py # Calcul des métriques de classification pour certain notebook de test
├── metric_2.py # Calcul des métriques de classification pour la pipeline général du projet
├── model_training.ipynb # Notebook principal pour l’entraînement et l’évaluation des modèles
├── rendu # Dossier contenant figures, rapports ou résultats générés
├── requirements.txt # Liste des dépendances Python
├── temp.ipynb # Notebook temporaire pour tests rapides
├── training # Module central du projet : modèles, scripts de training, sweeps hyperparamètres
├── carbon # Module pour mésurer l'empreinte carbone du projet à partir des statistiques de W&B
└── utils # Fonctions utilitaires (prétraitement, augmentation, outils de visualisation)
```

### Dossier `training`

Cœur du projet pour l’entraînement des modèles :

- **models/** : définitions des architectures CNN, ResNet, attention, générateurs de modèles et ECG-HuBERT.
- **sweeps/** : configurations de recherche d’hyperparamètres et scripts d’optimisation.
- **tests/** : validation unitaire et tests fonctionnels des modèles et pipelines.
- Scripts principaux (`train.py`, `evaluate.py`) permettent de lancer des expériences reproductibles.

## Méthodologie

1. **Prétraitement des signaux ECG** : normalisation par exemple, séparation train/val/test par enregistrements ou par patients pour éviter la fuite de données.
2. **Pipeline d’entraînement** : modulaire, intégrant early stopping, learning rate scheduler, validation croisée et suivi des métriques via **Weights & Biases (W&B)**.
3. **Modèles explorés** :
   - CNN 1D classiques
   - CNN avec blocs résiduels (ResNet)
   - CNN avec attention multi-têtes
   - Générateur d’architectures CNN flexibles
   - Modèle auto-supervisé ECG-HuBERT avec fine-tuning pour la tâche de classification
4. **Data augmentation** : bruit gaussien, décalage temporel, magnitude warping, diffeomorphic time warping, combinaison aléatoire via `AugmentedDataset`.
5. **Fine-tuning** : adaptation de modèles pré-entraînés sur la tâche spécifique de détection d’anomalies ECG.

## Outils utilisés

- **Python 3.x**
- **PyTorch** : construction et entraînement des modèles deep learning
- **Weights & Biases (W&B)** : suivi et visualisation des expériences
- **NumPy / Pandas / Matplotlib** : manipulation et visualisation des données ECG

## Installation et utilisation

1. Créer un environnement virtuel et installer les dépendances :

```bash
python -m venv env_dl
source env_dl/bin/activate  # Linux/Mac
env_dl\Scripts\activate     # Windows
pip install -r requirements.txt


```
