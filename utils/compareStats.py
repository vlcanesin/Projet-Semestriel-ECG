import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

class ECGResultPlotter:
    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)
        self.df.columns = self.df.columns.str.strip()
        print(f"✅ {len(self.df)} runs chargés.")

    def filter_by_project(self, keyword):
        """Filtre les runs si le NOM DU PROJET contient le mot-clé."""
        # On s'assure que la colonne existe
        if 'project_origin' not in self.df.columns:
            print("⚠️ Erreur : La colonne 'project_origin' est absente !")
            return pd.DataFrame()
            
        filtered_df = self.df[self.df['project_origin'].str.contains(keyword, case=False, na=False)]
        print(f"🎯 Filtrage projet '{keyword}' : {len(filtered_df)} runs trouvés.")
        return filtered_df

    def create_comparison_table(self, df_subset, metrics, groupby):
        """Crée un tableau résumé."""
        if df_subset.empty:
            return pd.DataFrame()

        # Vérification des colonnes pour éviter les crashs
        existing_metrics = [m for m in metrics if m in df_subset.columns]
        if not existing_metrics:
            print(f"⚠️ Aucune des métriques {metrics} n'a été trouvée.")
            return pd.DataFrame()

        table = df_subset.groupby(groupby)[existing_metrics].mean()
        return table

# --- EXÉCUTION ---

plotter = ECGResultPlotter("results_data/aggregated_results.csv")

# 1. Filtrer par projet (ex: crossval)
df_cv = plotter.filter_by_project("crossval")

# 2. Définir les métriques d'après TA liste de colonnes
# J'ai choisi les plus probables dans ta sortie :
my_metrics = ['valid/f1', 'valid/accuracy', 'valid/auc']

# 3. Définir le critère de groupe
# Comme 'model_type' n'est pas dans ta liste, on va utiliser 'run_name' 
# ou 'project_origin' pour comparer les expériences entre elles.
my_groupby = ['project_origin'] 

tableau = plotter.create_comparison_table(
    df_cv, 
    metrics=my_metrics, 
    groupby=my_groupby
)

if not tableau.empty:
    print("\n🏆 RÉSULTATS MOYENS PAR PROJET :")
    print(tableau)