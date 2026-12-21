# Clasificación de SMS Spam con Multinomial Naïve Bayes (desde cero)

**Prueba 2 — Estudio e implementación de algoritmos de minería de datos**  
**Curso:** Ingeniería de Datos (UFRO, 2026-2)  
**Integrantes:** Lorenzo Lopez y Eloy Prado

---

## 1. Descripción del Algoritmo

Este proyecto implementa desde cero en Python el clasificador **Multinomial Naïve Bayes** aplicado a la detección de mensajes de texto no deseados (`spam`) frente a mensajes legítimos (`ham`), sin utilizar librerías de Machine Learning (`scikit-learn` ni vectorizadores externos).

### Relación con el algoritmo teórico y pseudocódigo

1. **Preprocesamiento y tokenización (`MultinomialNaiveBayes.tokenize`):**
   - Conversión del texto a minúsculas.
   - Eliminación de signos de puntuación y caracteres especiales mediante expresiones regulares (`re`).
   - Separación en tokens alfanuméricos simples.

2. **Fase de entrenamiento (`MultinomialNaiveBayes.fit`):**
   - Cálculo de las probabilidades a priori de cada clase:
     $$P(Y = c) = \frac{N_c}{N}$$
   - Construcción del vocabulario global $V$ a partir del conjunto de entrenamiento y conteo de frecuencias de cada palabra $w$ por clase $c$.
   - Estimación de probabilidades condicionales con **suavizado de Laplace ($\alpha = 1$)** para evitar el problema de la probabilidad cero en palabras no observadas en una clase:
     $$P(w \mid c) = \frac{\text{conteo}(w, c) + \alpha}{\text{total\_palabras}(c) + \alpha \cdot |V|}$$

3. **Fase de predicción (`MultinomialNaiveBayes.predict_proba_log` y `predict`):**
   - Para evitar *underflow* numérico al multiplicar muchas probabilidades pequeñas, el producto se transforma en una suma de **log-probabilidades**:
     $$\text{score}(c \mid x) = \log P(Y = c) + \sum_{w \in x,\; w \in V} \log P(w \mid c)$$
   - La clase predicha corresponde a aquella con mayor puntaje logarítmico:
     $$\hat{y} = \arg\max_{c \in \{\text{ham}, \text{spam}\}} \text{score}(c \mid x)$$

---

## 2. Dataset

Se utiliza el conjunto de datos **SMS Spam Collection v.1**, compuesto por **5.574 mensajes SMS en inglés** etiquetados manualmente y separados por tabulación (`etiqueta\tmensaje`):

| Clase | Cantidad | Porcentaje |
| :--- | :---: | :---: |
| `ham` (legítimo) | 4.827 | 86,60% |
| `spam` (no deseado) | 747 | 13,40% |
| **Total** | **5.574** | **100,00%** |

### Referencia bibliográfica

> Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). *Contributions to the study of SMS spam filtering: new collection and results*. Proceedings of the 11th ACM Symposium on Document Engineering (ACM DOCENG'11), Mountain View, CA, USA, pp. 259–262.

---

## 3. Estructura del Repositorio

```text
Prueba2IngDeDatos/
├── data/
│   ├── SMSSpamCollection          # Dataset descomprimido (5.574 mensajes)
│   └── readme                     # Documentación original del dataset
├── results/
│   └── confusion_matrix.png       # Gráfico de la matriz de confusión generada
├── src/
│   ├── __init__.py
│   ├── naive_bayes.py             # Clase MultinomialNaiveBayes implementada desde cero
│   └── metrics.py                 # train_test_split estratificado, matriz de confusión y métricas
├── main.py                        # Script principal ejecutable
├── requirements.txt               # Detalle de dependencias (100% librería estándar)
├── sms+spam+collection.zip        # Archivo comprimido original del dataset
└── README.md                      # Documentación del proyecto
```

---

## 4. Dependencias e Instrucciones de Ejecución

### Dependencias
- **Python 3.9+** (probado en Python 3.13.2).
- La lógica del clasificador (`src/naive_bayes.py`) y de evaluación (`src/metrics.py`) está implementada **100% con la librería estándar de Python** (`math`, `re`, `random`, `collections`, `pathlib`).
- De forma opcional, para exportar el gráfico `results/confusion_matrix.png`, el script utiliza `matplotlib` si está instalado o `Pillow` como respaldo. Si ninguno está presente, la ejecución completa igualmente en consola sin errores.

### Ejecución
Desde la raíz del repositorio, ejecuta:

```bash
python main.py
```

El script realiza automáticamente:
1. Carga del dataset `data/SMSSpamCollection`.
2. División estratificada **80% entrenamiento (4.460 mensajes) / 20% prueba (1.114 mensajes)** con semilla fija `seed = 42`.
3. Entrenamiento de `MultinomialNaiveBayes(alpha=1.0)`.
4. Evaluación sobre el conjunto de prueba, impresión de la matriz de confusión y métricas, y guardado de `results/confusion_matrix.png`.
5. Listado de las 10 palabras más asociadas a `spam` y a `ham` mediante razón de log-verosimilitud.
6. Demostración práctica clasificando 4 mensajes SMS nuevos mostrando los puntajes logarítmicos por clase.

---

## 5. Resultados Obtenidos

Con partición estratificada **80/20** (`seed = 42`) y suavizado de Laplace ($\alpha = 1.0$), el modelo aprende un vocabulario de **7.711 palabras únicas** ($P(\text{ham}) = 0.8659$, $P(\text{spam}) = 0.1341$).

### Matriz de Confusión (Conjunto de Prueba: 1.114 mensajes, clase positiva: `spam`)

| | **Predicho: `ham`** | **Predicho: `spam`** |
| :--- | :---: | :---: |
| **Real: `ham`** | **963** (TN) | **2** (FP) |
| **Real: `spam`** | **15** (FN) | **134** (TP) |

![Matriz de Confusión](results/confusion_matrix.png)

### Métricas de Desempeño

| Métrica | Valor | Porcentaje |
| :--- | :---: | :---: |
| **Exactitud (Accuracy)** | `0.9847` | **98,47%** |
| **Tasa de Error** | `0.0153` | **1,53%** |
| **Precisión (Precision)** | `0.9853` | **98,53%** |
| **Sensibilidad (Recall)** | `0.8993` | **89,93%** |
| **F1-Score** | `0.9404` | **94,04%** |

### Top 10 Palabras más Asociadas a cada Clase (Log-Ratio)

| # | Palabra (`spam`) | Log-Ratio | Conteo (`spam`) | Palabra (`ham`) | Log-Ratio | Conteo (`ham`) |
| :-: | :--- | :---: | :---: | :--- | :---: | :---: |
| 1 | `claim` | 5.5538 | 91 | `gt` | 4.4233 | 233 |
| 2 | `prize` | 5.3759 | 76 | `lt` | 4.4060 | 229 |
| 3 | `150p` | 5.0394 | 54 | `he` | 4.2150 | 189 |
| 4 | `tone` | 4.9441 | 49 | `lor` | 3.8278 | 128 |
| 5 | `18` | 4.8162 | 43 | `she` | 3.7637 | 120 |
| 6 | `guaranteed` | 4.7456 | 40 | `da` | 3.7386 | 117 |
| 7 | `www` | 4.7209 | 79 | `later` | 3.5929 | 101 |
| 8 | `500` | 4.6956 | 38 | `happy` | 3.4338 | 86 |
| 9 | `1000` | 4.5584 | 33 | `said` | 3.2720 | 73 |
| 10 | `cs` | 4.5584 | 33 | `ask` | 3.2164 | 69 |

---

## 6. Video Demostrativo
https://drive.google.com/file/d/1vRZ3f227bhJrFonob0DhmkAwWXZFfEVw/view?usp=sharing
