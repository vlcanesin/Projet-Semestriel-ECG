import wandb
import pandas as pd
import os
import joblib

# 1. Initialisation
api = wandb.Api()
entity = "ecg-xai"
# Liste des mots-clés (on ajoute "leave" au cas où "lave" était une faute de frappe)
keywords = ["leave", "lave", "eval", "crossval"]

print(f"--- Début de l'extraction pour l'entité : {entity} ---")

summary_list = []
history_dict = {}

# 2. Itération sur TOUS les projets de l'entité
projects = api.projects(entity=entity)
filtered_projects = [p for p in projects if any(k in p.name.lower() for k in keywords)]

print(f"Projets correspondants aux mots-clés trouvés : {[p.name for p in filtered_projects]}")

for project in filtered_projects:
    print(f"\n📦 Analyse du projet : {project.name}")
    runs = api.runs(f"{entity}/{project.name}")
    print(f"   -> {len(runs)} runs trouvés.")

    for run in runs:
        # A. Configuration
        config = {k: v for k, v in run.config.items() if not k.startswith('_')}
        
        # B. Résumé des performances
        summary = {k: v for k, v in run.summary._json_dict.items() if not k.startswith('_')}
        
        # C. Agrégation des métadonnées
        run_info = {**config, **summary}
        run_info['project_origin'] = project.name # Pour savoir d'où vient la donnée
        run_info['run_name'] = run.name
        run_info['run_id'] = run.id
        summary_list.append(run_info)
        
        # D. Historique (Courbes) - Attention : peut être lourd si beaucoup de runs
        try:
            history = run.history()
            history_dict[run.id] = {
                'project': project.name,
                'name': run.name,
                'data': history
            }
        except Exception as e:
            print(f"      ⚠️ Impossible de récupérer l'historique pour {run.name}")

# 3. Sauvegarde consolidée
os.makedirs("results_data", exist_ok=True)

if summary_list:
    df_summary = pd.DataFrame(summary_list)
    # Nettoyage : supprimer les colonnes totalement vides
    df_summary = df_summary.dropna(axis=1, how='all')
    df_summary.to_csv("results_data/aggregated_results.csv", index=False)
    
    joblib.dump(history_dict, "results_data/aggregated_histories.pkl")

    print("\n" + "="*40)
    print(f"✅ EXTRACTION TERMINÉE")
    print(f"Nombre total de runs collectés : {len(df_summary)}")
    print(f"Fichier créé : results_data/aggregated_results.csv")
    print("="*40)
else:
    print("\n❌ Aucun run trouvé avec ces mots-clés.")