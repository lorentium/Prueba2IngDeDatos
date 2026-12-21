"""Paquete de implementación desde cero de Multinomial Naïve Bayes y métricas."""

from .naive_bayes import MultinomialNaiveBayes
from .metrics import (
    train_test_split,
    confusion_matrix,
    accuracy_score,
    error_rate,
    precision_score,
    recall_score,
    f1_score,
    evaluate_classification,
)

__all__ = [
    "MultinomialNaiveBayes",
    "train_test_split",
    "confusion_matrix",
    "accuracy_score",
    "error_rate",
    "precision_score",
    "recall_score",
    "f1_score",
    "evaluate_classification",
]
