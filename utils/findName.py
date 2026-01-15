import wandb
api = wandb.Api()

# Liste tous les projets de l'entité
projects = api.projects(entity="ecg-xai")
print("Projets trouvés dans 'ecg-xai' :")
for project in projects:
    print(f"- {project.name}")