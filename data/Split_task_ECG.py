# séparation suivant les ECG 

import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Charger le CSV task (3 ou 5)
df = pd.read_csv("ecg_dataset_task5.csv")

# 2. Split des ECG (pas par patient)
train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=42, shuffle=True
)

train_df, val_df = train_test_split(
    train_df, test_size=0.25, random_state=42, shuffle=True
)
# -> 60% train / 20% val / 20% test

# 3. Ajouter split
train_df["split"] = "train"
val_df["split"] = "val"
test_df["split"] = "test"

# 4. Sauvegarde avec le même ordre des colonnes
cols = df.columns  # garde l’ordre original

# ATTENTION : changer le nom des fichiers en fonction de la task 
train_df[cols].to_csv("task5_train_ECG.csv", index=False)
val_df[cols].to_csv("task5_val_ECG.csv", index=False)
test_df[cols].to_csv("task5_test_ECG.csv", index=False)

print("Séparation par ECG terminée !")
print("Taille train:", len(train_df))
print("Taille val :", len(val_df))
print("Taille test:", len(test_df))
