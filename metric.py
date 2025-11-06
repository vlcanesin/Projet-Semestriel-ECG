import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

class MetricsEvaluator:
    """
    Classe utilitaire pour évaluer un modèle (ECG ou autre) avec Matplotlib uniquement.
    Elle calcule les métriques principales et affiche les graphiques correspondants.
    """
    def __init__(self, y_true, y_pred):
        # Stocke les vraies valeurs et les prédictions
        self.y_true = np.array(y_true)
        self.y_pred = np.array(y_pred)

    # ========== MÉTRIQUES DE BASE ==========

    def accuracy(self):
        """Pourcentage de prédictions correctes."""
        return accuracy_score(self.y_true, self.y_pred)

    def precision(self, average='weighted'):
        """Parmi les prédictions positives, combien sont correctes."""
        return precision_score(self.y_true, self.y_pred, average=average, zero_division=0)

    def recall(self, average='weighted'):
        """Parmi les vraies valeurs positives, combien ont été retrouvées."""
        return recall_score(self.y_true, self.y_pred, average=average, zero_division=0)

    def f1(self, average='weighted'):
        """Moyenne entre précision et rappel."""
        return f1_score(self.y_true, self.y_pred, average=average, zero_division=0)

    # ========== RAPPORTS & MATRICES ==========

    def classification_report(self):
        """Retourne un rapport complet par classe (texte)."""
        return classification_report(self.y_true, self.y_pred)

    def confusion_matrix(self, normalize=None, display=True, cmap='Blues'):
        """
        Calcule et affiche la matrice de confusion avec Matplotlib uniquement.
        - normalize='true' : affiche les pourcentages
        - display=False : ne fait qu’un calcul sans affichage
        """
        cm = confusion_matrix(self.y_true, self.y_pred, normalize=normalize)

        if display:
            fig, ax = plt.subplots(figsize=(6, 5))
            im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
            ax.figure.colorbar(im, ax=ax)
            ax.set_title("Matrice de confusion")
            ax.set_xlabel("Prédictions")
            ax.set_ylabel("Vérités terrain")

            # Ajouter les valeurs dans chaque case
            fmt = ".2f" if normalize else "d"
            thresh = cm.max() / 2.
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, format(cm[i, j], fmt),
                            ha="center", va="center",
                            color="white" if cm[i, j] > thresh else "black")

            plt.tight_layout()
            plt.show()

        return cm

    # ========== COURBES D'ENTRAÎNEMENT ==========

    def plot_training_curves(self, train_loss, valid_loss, train_accs, valid_accs):
        """Affiche les courbes de perte et de précision pendant l'entraînement."""
        fig, axs = plt.subplots(1, 2, figsize=(12, 5))

        # Courbe de perte
        axs[0].plot(train_loss, label='Train Loss', marker='o')
        axs[0].plot(valid_loss, label='Val Loss', marker='o')
        axs[0].set_title('Courbes de perte')
        axs[0].set_xlabel('Époques')
        axs[0].set_ylabel('Perte')
        axs[0].legend()
        axs[0].grid(True)

        # Courbe de précision
        axs[1].plot(train_accs, label='Train Accuracy', marker='o')
        axs[1].plot(valid_accs, label='Val Accuracy', marker='o')
        axs[1].set_title('Courbes de précision')
        axs[1].set_xlabel('Époques')
        axs[1].set_ylabel('Précision')
        axs[1].legend()
        axs[1].grid(True)

        plt.show()

    # ========== RÉSUMÉ GLOBAL ==========

    def summary(self):
        """Affiche les métriques principales ensemble."""
        summary = {
            "Accuracy": self.accuracy(),
            "Precision": self.precision(),
            "Recall": self.recall(),
            "F1": self.f1()
        }
        print("\n===== Résumé des métriques =====")
        for k, v in summary.items():
            print(f"{k:<10}: {v:.4f}")
        print("===============================")
        return summary
