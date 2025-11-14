# séparation suivant les patients 

import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Charger le CSV task (3 ou 5)
df = pd.read_csv("ecg_dataset_task5.csv")

# 2. Créer un patient_id numérique de 0 à N-1
unique_patients = sorted(df["patient_original_id"].unique())
patient2id = {pid: i for i, pid in enumerate(unique_patients)}
df["patient_id"] = df["patient_original_id"].map(patient2id)

# Vérifier que ça va de 0 à nombre de patients - 1
print("Patient IDs min/max:", df["patient_id"].min(), df["patient_id"].max())

# 3. Récupérer la liste unique des patients
patients = df["patient_id"].unique()

# 4. Split patient → train/test (80% / 20%)
train_patients, test_patients = train_test_split(
    patients, test_size=0.2, random_state=42
)

# 5. Split train → train/val (75% / 25% du train)
train_patients, val_patients = train_test_split(
    train_patients, test_size=0.25, random_state=42
)
# Résultat final : 60% train / 20% val / 20% test

# 6. Ajouter une colonne "split" dans le dataframe
df["split"] = "train"
df.loc[df["patient_id"].isin(val_patients), "split"] = "val"
df.loc[df["patient_id"].isin(test_patients), "split"] = "test"


# 7. Sauvegarder les 3 fichiers avec patient_id en première colonne
cols = ["patient_id"] + [c for c in df.columns if c != "patient_id"]

# ATTENTION : changer les noms des fichiers en fonction de la task faite
df[cols][df["split"]=="train"].to_csv("task5_train_patient.csv", index=False)
df[cols][df["split"]=="val"].to_csv("task5_val_patient.csv", index=False)
df[cols][df["split"]=="test"].to_csv("task5_test_patient.csv", index=False)

print("Séparation Task 3 terminée !")

# 8. Vérifications
print("Nombre de patients dans chaque split :")
print("Train:", len(train_patients))
print("Val:", len(val_patients))
print("Test:", len(test_patients))

# Vérifier que les patients ne se chevauchent pas
print("Chevauchement train/val:", len(set(train_patients) & set(val_patients)))
print("Chevauchement train/test:", len(set(train_patients) & set(test_patients)))
print("Chevauchement val/test:", len(set(val_patients) & set(test_patients)))

# Facultatif : vérifier qu'un patient n'apparait que dans un CSV final
train_ids = set(df[df["split"]=="train"]["patient_id"])
val_ids   = set(df[df["split"]=="val"]["patient_id"])
test_ids  = set(df[df["split"]=="test"]["patient_id"])

print("Chevauchement IDs CSV :")
print("Train & Val:", train_ids & val_ids)
print("Train & Test:", train_ids & test_ids)
print("Val & Test:", val_ids & test_ids)
