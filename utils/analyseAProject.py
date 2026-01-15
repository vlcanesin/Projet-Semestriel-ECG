import wandb
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

class WandbAnalyzer:
    def __init__(self, entity, project):
        self.api = wandb.Api()
        self.entity = entity
        self.project = project
        self.df = None

    def fetch_runs(self, name_contains=""):
        """Récupère les runs dont le nom contient une chaîne spécifique."""
        print(f"--- Extraction des runs contenant '{name_contains}' dans {self.project} ---")
        runs = self.api.runs(f"{self.entity}/{self.project}")
        
        data = []
        for run in runs:
            if name_contains.lower() in run.name.lower():
                # Fusion de la config et du summary
                config = {k: v for k, v in run.config.items() if not k.startswith('_')}
                summary = {k: v for k, v in run.summary._json_dict.items() if not k.startswith('_')}
                
                row = {**config, **summary}
                row['run_name'] = run.name
                data.append(row)
        
        self.df = pd.DataFrame(data)
        print(f"✅ {len(self.df)} runs récupérés.")
        return self.df

    def plot_comparison(self, metric='val_f1_score', group_by='model_type', split_by=None):
        """Génère un graphique à barres comparatif."""
        if self.df is None or self.df.empty:
            print("Erreur : Aucune donnée à afficher.")
            return

        plt.figure(figsize=(12, 6))
        sns.set_theme(style="whitegrid")

        # Création du barplot
        ax = sns.barplot(
            data=self.df, 
            x=group_by, 
            y=metric, 
            hue=split_by, 
            palette="viridis"
        )

        plt.title(f'Comparaison des performances ({metric})', fontsize=15)
        plt.ylabel(metric.replace('_', ' ').title())
        plt.xlabel(group_by.replace('_', ' ').title())
        plt.ylim(0, 1.1) # Pour des scores entre 0 et 1
        
        # Ajout des valeurs au-dessus des barres
        for p in ax.patches:
            ax.annotate(format(p.get_height(), '.2f'), 
                        (p.get_x() + p.get_width() / 2., p.get_height()), 
                        ha = 'center', va = 'center', 
                        xytext = (0, 9), 
                        textcoords = 'offset points')

        plt.tight_layout()
        plt.show()

    def get_summary_table(self, metrics=['val_f1_score', 'val_loss'], groupby=['model_type']):
        """Retourne un tableau synthétique moyen par catégorie."""
        return self.df.groupby(groupby)[metrics].mean().sort_values(by=metrics[0], ascending=False)

# ==========================================
# UTILISATION DU SCRIPT
# ==========================================

# 1. Configurer tes accès
ENTITY = "ecg-xai"
PROJECT = "Projet-Semestriel-ECG" # Mets le nom exact ici

analyzer = WandbAnalyzer(ENTITY, PROJECT)

# 2. Extraire les runs (ex: uniquement les évaluations finales)
# Tu peux changer "eval" par "patient", "crossval", etc.
df_results = analyzer.fetch_runs(name_contains="eval")

if not df_results.empty:
    # 3. Afficher le tableau de stats dans la console (pour ta slide 6)
    # On groupe par modèle ET par stratégie de split si tu as une colonne 'split_type'
    print("\n--- Tableau Récapitulatif ---")
    summary = analyzer.get_summary_table(groupby=['model_type'])
    print(summary)

    # 4. Générer le graphique comparatif
    # Si tu as une colonne 'augmentation' (True/False), mets split_by='augmentation'
    analyzer.plot_comparison(metric='val_f1_score', group_by='model_type')