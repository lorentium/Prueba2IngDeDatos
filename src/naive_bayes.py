from __future__ import annotations
import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Set, Tuple


class MultinomialNaiveBayes:
    """
    Clasificador Multinomial Naïve Bayes para texto implementado desde cero.

    Attributes:
        alpha: Parámetro de suavizado de Laplace (por defecto 1.0).
        classes_: Lista ordenada de clases observadas en entrenamiento.
        class_counts_: Número de documentos por clase en entrenamiento.
        class_priors_: Probabilidad a priori P(Y) para cada clase.
        class_log_priors_: Logaritmo natural de P(Y) para cada clase.
        word_counts_: Conteo de apariciones de cada palabra por clase.
        total_words_per_class_: Total de tokens acumulados en cada clase.
        vocabulary_: Conjunto de palabras únicas vistas en entrenamiento (V).
        vocab_size_: Tamaño del vocabulario |V|.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("El parámetro de suavizado alpha debe ser mayor que 0.")
        self.alpha: float = float(alpha)

        self.classes_: List[str] = []
        self.class_counts_: Dict[str, int] = {}
        self.class_priors_: Dict[str, float] = {}
        self.class_log_priors_: Dict[str, float] = {}
        self.word_counts_: Dict[str, Counter] = {}
        self.total_words_per_class_: Dict[str, int] = {}
        self.vocabulary_: Set[str] = set()
        self.vocab_size_: int = 0
        self._word_log_probs: Dict[str, Dict[str, float]] = {}
        self._unseen_word_log_prob: Dict[str, float] = {}
        self._is_fitted: bool = False

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """
        Preprocesa y tokeniza un texto en una lista de palabras simples.

        Pasos:
            1. Convierte el texto completo a minúsculas.
            2. Elimina signos de puntuación y caracteres especiales.
            3. Extrae tokens alfanuméricos separados.
        """
        cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        return cleaned.split()

    def fit(self, X: Iterable[str], y: Iterable[str]) -> "MultinomialNaiveBayes":
        """
        Entrena el modelo calculando probabilidades a priori y condicionales.

        Fórmula con suavizado de Laplace:
            P(w | c) = (conteo(w, c) + alpha) / (total_palabras(c) + alpha * |V|)
        """
        documents = list(X)
        labels = list(y)

        if len(documents) != len(labels):
            raise ValueError("X e y deben tener la misma longitud.")
        if not documents:
            raise ValueError("El conjunto de entrenamiento no puede estar vacío.")

        total_docs = len(documents)
        self.classes_ = sorted(set(labels))
        self.class_counts_ = {c: 0 for c in self.classes_}
        self.word_counts_ = {c: Counter() for c in self.classes_}
        self.total_words_per_class_ = {c: 0 for c in self.classes_}
        self.vocabulary_ = set()

        # 1. Conteo de documentos y frecuencia de palabras por clase
        for doc, label in zip(documents, labels):
            self.class_counts_[label] += 1
            tokens = self.tokenize(doc)
            self.word_counts_[label].update(tokens)
            self.total_words_per_class_[label] += len(tokens)
            self.vocabulary_.update(tokens)

        self.vocab_size_ = len(self.vocabulary_)

        # 2. Cálculo de probabilidades a priori P(Y) y condicionales P(w | Y)
        self.class_priors_ = {}
        self.class_log_priors_ = {}
        self._word_log_probs = {}
        self._unseen_word_log_prob = {}

        for c in self.classes_:
            prior = self.class_counts_[c] / total_docs
            self.class_priors_[c] = prior
            self.class_log_priors_[c] = math.log(prior)

            denominator = self.total_words_per_class_[c] + self.alpha * self.vocab_size_
            self._unseen_word_log_prob[c] = math.log(self.alpha / denominator)
            self._word_log_probs[c] = {
                word: math.log((count + self.alpha) / denominator)
                for word, count in self.word_counts_[c].items()
            }

        self._is_fitted = True
        return self

    def _check_is_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("El modelo debe entrenarse con fit() antes de predecir.")

    def word_probability(self, word: str, class_label: str) -> float:
        """Devuelve P(w | class_label) aplicando suavizado de Laplace."""
        self._check_is_fitted()
        count = self.word_counts_[class_label].get(word, 0)
        denominator = self.total_words_per_class_[class_label] + self.alpha * self.vocab_size_
        return (count + self.alpha) / denominator

    def predict_proba_log(self, X: Iterable[str]) -> List[Dict[str, float]]:
        """
        Calcula el puntaje logarítmico por clase para cada documento.

        Para cada documento d y cada clase c:
            score(c | d) = log P(Y = c) + sum_{w in d, w in V} log P(w | Y = c)

        Las palabras fuera del vocabulario de entrenamiento (OOV) se ignoran,
        siguiendo la formulación estándar de Multinomial Naïve Bayes.
        """
        self._check_is_fitted()
        results: List[Dict[str, float]] = []

        for doc in X:
            tokens = self.tokenize(doc)
            scores: Dict[str, float] = {}
            for c in self.classes_:
                log_score = self.class_log_priors_[c]
                class_log_probs = self._word_log_probs[c]
                unseen_in_class_log_prob = self._unseen_word_log_prob[c]

                for token in tokens:
                    if token in self.vocabulary_:
                        log_score += class_log_probs.get(token, unseen_in_class_log_prob)
                scores[c] = log_score
            results.append(scores)

        return results

    def predict(self, X: Iterable[str]) -> List[str]:
        """Predice la clase más probable (argmax) para cada documento."""
        log_scores_list = self.predict_proba_log(X)
        return [max(scores, key=scores.get) for scores in log_scores_list]

    def get_top_words(
        self,
        class_label: str,
        other_class: str,
        top_n: int = 10,
    ) -> List[Tuple[str, float, float, int]]:
        """
        Obtiene las `top_n` palabras más fuertemente asociadas a `class_label`.

        Usa la razón de log-verosimilitud (log-likelihood ratio):
            log( P(w | class_label) / P(w | other_class) )
        que corresponde directamente al peso discriminativo de cada palabra en
        la frontera de decisión de Multinomial Naïve Bayes.

        Returns:
            Lista de tuplas (palabra, log_ratio, P(w | class_label), conteo_en_clase).
        """
        self._check_is_fitted()
        if class_label not in self.classes_ or other_class not in self.classes_:
            raise ValueError("Las clases especificadas no existen en el modelo.")

        scored_words: List[Tuple[str, float, float, int]] = []
        for word in self.vocabulary_:
            p_target = self.word_probability(word, class_label)
            p_other = self.word_probability(word, other_class)
            log_ratio = math.log(p_target / p_other)
            count_in_target = self.word_counts_[class_label].get(word, 0)
            scored_words.append((word, log_ratio, p_target, count_in_target))

        scored_words.sort(key=lambda item: (item[1], item[3]), reverse=True)
        return scored_words[:top_n]
