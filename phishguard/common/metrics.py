"""Metriques communes : les memes pour les e-mails et les URL."""
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)


def evaluate(y_true, scores, threshold=0.5) -> dict:
    y_pred = [int(s >= threshold) for s in scores]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "rappel": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        # L'AUC n'existe pas si une seule classe est presente
        "roc_auc": roc_auc_score(y_true, scores) if len(set(y_true)) == 2 else None,
        "taux_faux_positifs": fp / (fp + tn) if fp + tn else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
