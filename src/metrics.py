from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple, TypeVar

T = TypeVar("T")


def train_test_split(
    X: Sequence[T],
    y: Sequence[str],
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[List[T], List[T], List[str], List[str]]:
    """
    Divide el dataset de forma estratificada en entrenamiento y prueba.
    Mantiene la proporción original de cada clase tanto en entrenamiento como
    en prueba y usa una semilla fija para garantizar reproducibilidad.
    """
    if len(X) != len(y):
        raise ValueError("X e y deben tener la misma longitud.")
    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size debe estar entre 0 y 1.")

    rng = random.Random(seed)
    indices_by_class: Dict[str, List[int]] = defaultdict(list)

    for idx, label in enumerate(y):
        indices_by_class[label].append(idx)

    train_indices: List[int] = []
    test_indices: List[int] = []

    for label in sorted(indices_by_class.keys()):
        class_indices = indices_by_class[label]
        rng.shuffle(class_indices)
        n_test = int(round(len(class_indices) * test_size))
        n_test = max(1, min(len(class_indices) - 1, n_test))
        test_indices.extend(class_indices[:n_test])
        train_indices.extend(class_indices[n_test:])

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    X_train = [X[i] for i in train_indices]
    X_test = [X[i] for i in test_indices]
    y_train = [y[i] for i in train_indices]
    y_test = [y[i] for i in test_indices]

    return X_train, X_test, y_train, y_test


def confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    positive_label: str = "spam",
    negative_label: str = "ham",
) -> Dict[str, int]:
    """
    Calcula los cuatro cuadrantes de la matriz de confusión binaria.
    Considera `positive_label` (por defecto `spam`) como clase positiva:
        - TP: Real spam, predicho spam
        - TN: Real ham, predicho ham
        - FP: Real ham, predicho spam
        - FN: Real spam, predicho ham
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true e y_pred deben tener la misma longitud.")

    tp = tn = fp = fn = 0
    for actual, predicted in zip(y_true, y_pred):
        if actual == positive_label and predicted == positive_label:
            tp += 1
        elif actual == negative_label and predicted == negative_label:
            tn += 1
        elif actual == negative_label and predicted == positive_label:
            fp += 1
        elif actual == positive_label and predicted == negative_label:
            fn += 1
        else:
            raise ValueError(
                f"Etiqueta inesperada encontrada: real={actual!r}, predicha={predicted!r}"
            )

    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def accuracy_score(tp: int, tn: int, fp: int, fn: int) -> float:
    """Exactitud: (TP + TN) / (TP + TN + FP + FN)."""
    total = tp + tn + fp + fn
    return (tp + tn) / total if total > 0 else 0.0


def error_rate(tp: int, tn: int, fp: int, fn: int) -> float:
    """Tasa de error: (FP + FN) / (TP + TN + FP + FN)."""
    total = tp + tn + fp + fn
    return (fp + fn) / total if total > 0 else 0.0


def precision_score(tp: int, fp: int) -> float:
    """Precisión (Precision): TP / (TP + FP)."""
    denom = tp + fp
    return tp / denom if denom > 0 else 0.0


def recall_score(tp: int, fn: int) -> float:
    """Sensibilidad (Recall): TP / (TP + FN)."""
    denom = tp + fn
    return tp / denom if denom > 0 else 0.0


def f1_score(precision: float, recall: float) -> float:
    """F1-Score: media armónica entre precisión y sensibilidad."""
    denom = precision + recall
    return (2.0 * precision * recall) / denom if denom > 0 else 0.0


def evaluate_classification(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    positive_label: str = "spam",
    negative_label: str = "ham",
) -> Dict[str, object]:
    """Calcula la matriz de confusión y todas las métricas de clasificación."""
    cm = confusion_matrix(
        y_true,
        y_pred,
        positive_label=positive_label,
        negative_label=negative_label,
    )
    tp, tn, fp, fn = cm["tp"], cm["tn"], cm["fp"], cm["fn"]

    acc = accuracy_score(tp, tn, fp, fn)
    err = error_rate(tp, tn, fp, fn)
    prec = precision_score(tp, fp)
    rec = recall_score(tp, fn)
    f1 = f1_score(prec, rec)

    return {
        "confusion_matrix": cm,
        "accuracy": acc,
        "error_rate": err,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "total_samples": tp + tn + fp + fn,
        "positive_label": positive_label,
        "negative_label": negative_label,
    }
