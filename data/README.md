# Dossier `data`

Ce dossier regroupe l’ensemble des **données utilisées dans le projet**, ainsi que les **scripts permettant de générer les différents splits** (train / validation / test) selon les tâches étudiées.

## Objectif du dossier

La partie `data` contient :

- Les jeux de données ECG pour **Task 3** et **Task 5**
- Les séparations des données selon deux stratégies :

  - **Split ECG** (par segments ECG)
  - **Split patient** (par patient)

- Les versions **augmentées** des données d’entraînement
- Les scripts Python permettant de **recréer automatiquement les splits**

## Structure du dossier

```
.
├── README.md
├── Split_task_ECG.py
├── Split_task_patient.py
├── ecg_dataset_task3.csv
├── ecg_dataset_task5.csv
├── task3_test_ECG.csv
├── task3_test_patient.csv
├── task3_train_ECG.csv
├── task3_train_aug_bruit.csv
├── task3_train_aug_decalage.csv
├── task3_train_aug_ecgaugmentor.csv
├── task3_train_aug_gmm.csv
├── task3_train_aug_magnitude_warping.csv
├── task3_train_patient.csv
├── task3_val_ECG.csv
├── task3_val_patient.csv
├── task5_test_ECG.csv
├── task5_test_patient.csv
├── task5_train_ECG.csv
├── task5_train_patient.csv
├── task5_val_ECG.csv
└── task5_val_patient.csv
```

## Description des fichiers

### Jeux de données principaux

- `ecg_dataset_task3.csv` : Dataset ECG complet pour la **Task 3**
- `ecg_dataset_task5.csv` : Dataset ECG complet pour la **Task 5**

Ces fichiers servent de base pour générer les différents splits.

### Splits des données

Pour chaque tâche (**Task 3** et **Task 5**), les données sont séparées en :

- **Train**
- **Validation**
- **Test**

Et selon deux méthodes :

#### Split ECG

Séparation basée sur les **segments ECG**, sans contrainte d’indépendance patient.

Exemples :

- `task3_train_ECG.csv`
- `task3_val_ECG.csv`
- `task3_test_ECG.csv`
- `task5_train_ECG.csv`
- `task5_val_ECG.csv`
- `task5_test_ECG.csv`

#### Split patient

Séparation garantissant qu’un **patient n’apparaît que dans un seul split** (train, val ou test).

Exemples :

- `task3_train_patient.csv`
- `task3_val_patient.csv`
- `task3_test_patient.csv`
- `task5_train_patient.csv`
- `task5_val_patient.csv`
- `task5_test_patient.csv`

### Données augmentées (Task 3 – Train)

Plusieurs méthodes d’augmentation ont été appliquées aux données d’entraînement de la Task 3 :

- `task3_train_aug_bruit.csv` : ajout de bruit
- `task3_train_aug_decalage.csv` : décalage temporel
- `task3_train_aug_ecgaugmentor.csv` : augmentation via ECGAugmentor
- `task3_train_aug_gmm.csv` : génération basée sur un modèle GMM
- `task3_train_aug_magnitude_warping.csv` : déformation de magnitude

Ces fichiers sont utilisés uniquement pour l’entraînement des modèles.

## Scripts de génération des splits

Deux scripts Python sont fournis pour recréer automatiquement les séparations des données :

### `Split_task_ECG.py`

- Permet de générer les splits **ECG** (train / val / test)
- Fonctionne pour **Task 3** et **Task 5**
- Le choix de la tâche (**task 3 ou task 5**) doit être modifié directement dans le script

### `Split_task_patient.py`

- Permet de générer les splits **par patient**
- Fonctionne également pour **Task 3** et **Task 5**
- Le choix de la tâche doit aussi être modifié dans le fichier

## Remarques

- Les fichiers présents dans ce dossier correspondent aux **splits finaux utilisés dans le projet**
- Les scripts permettent de garantir la **reproductibilité** des séparations
- Toute modification des paramètres de split ou de la tâche nécessite de relancer les scripts Python
