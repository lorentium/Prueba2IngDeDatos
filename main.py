"""
Autores: Lorenzo Lopez y Eloy Prado
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

from src.metrics import evaluate_classification, train_test_split
from src.naive_bayes import MultinomialNaiveBayes

DATASET_PATH = Path("data") / "SMSSpamCollection"
RESULTS_DIR = Path("results")
CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"
SEED = 42
TEST_SIZE = 0.2
ALPHA = 1.0


def load_sms_dataset(filepath: Path) -> Tuple[List[str], List[str]]:
    """Carga el dataset SMSSpamCollection separado por tabulación."""
    if not filepath.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo del dataset en: {filepath.resolve()}"
        )

    messages: List[str] = []
    labels: List[str] = []

    with filepath.open("r", encoding="utf-8") as file:
        for line_num, raw_line in enumerate(file, start=1):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t", maxsplit=1)
            if len(parts) != 2:
                raise ValueError(
                    f"Formato inválido en la línea {line_num}: se esperaba 'etiqueta\\tmensaje'."
                )
            label, message = parts
            labels.append(label.strip().lower())
            messages.append(message)

    return messages, labels


def save_confusion_matrix_image(cm: Dict[str, int], output_path: Path) -> str:
    """
    Guarda un gráfico de la matriz de confusión en PNG.
    Intenta usar matplotlib si está instalado; de lo contrario usa Pillow (PIL)
    para generar una imagen PNG limpia y lista para el informe.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tp, tn, fp, fn = cm["tp"], cm["tn"], cm["fp"], cm["fn"]
    total = tp + tn + fp + fn

    # Opción 1: matplotlib (si está disponible)
    try:
        import matplotlib.pyplot as plt  # type: ignore

        matrix = [[tn, fp], [fn, tp]]
        cell_labels = [
            [f"TN\n{tn}\n({tn / total * 100:.2f}%)", f"FP\n{fp}\n({fp / total * 100:.2f}%)"],
            [f"FN\n{fn}\n({fn / total * 100:.2f}%)", f"TP\n{tp}\n({tp / total * 100:.2f}%)"],
        ]

        fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=150)
        im = ax.imshow(matrix, cmap="Blues")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["ham (Negativa)", "spam (Positiva)"], fontsize=11)
        ax.set_yticklabels(["ham (Negativa)", "spam (Positiva)"], fontsize=11)
        ax.set_xlabel("Clase Predicha", fontsize=12, fontweight="bold")
        ax.set_ylabel("Clase Real", fontsize=12, fontweight="bold")
        ax.set_title(
            "Matriz de Confusión — Multinomial Naïve Bayes\n(SMS Spam Collection, 80/20, α = 1)",
            fontsize=12,
            fontweight="bold",
            pad=14,
        )

        threshold = max(tn, fp, fn, tp) / 2.0
        for row in range(2):
            for col in range(2):
                color = "white" if matrix[row][col] > threshold else "#1a1a1a"
                ax.text(
                    col,
                    row,
                    cell_labels[row][col],
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=12,
                    fontweight="bold",
                )

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close(fig)
        return "matplotlib"
    except ImportError:
        pass

    # Opción 2: Pillow (PIL) como respaldo sin requerir matplotlib
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore

        width, height = 820, 660
        img = Image.new("RGB", (width, height), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)

        def load_font(size: int, bold: bool = False):
            candidates = (
                ["arialbd.ttf", "DejaVuSans-Bold.ttf", "segoeuib.ttf"]
                if bold
                else ["arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"]
            )
            for name in candidates:
                try:
                    return ImageFont.truetype(name, size)
                except OSError:
                    continue
            return ImageFont.load_default()

        font_title = load_font(22, bold=True)
        font_subtitle = load_font(15, bold=False)
        font_axis = load_font(17, bold=True)
        font_tick = load_font(15, bold=False)
        font_cell_num = load_font(30, bold=True)
        font_cell_sub = load_font(15, bold=False)

        # Títulos
        draw.text(
            (width // 2, 34),
            "Matriz de Confusión — Multinomial Naïve Bayes",
            fill=(20, 33, 61),
            font=font_title,
            anchor="mm",
        )
        draw.text(
            (width // 2, 64),
            f"SMS Spam Collection (Prueba: {total} mensajes | seed={SEED}, alpha={ALPHA})",
            fill=(90, 100, 115),
            font=font_subtitle,
            anchor="mm",
        )

        # Geometría de la grilla 2x2
        grid_left, grid_top = 240, 145
        cell_w, cell_h = 250, 195
        max_val = max(tn, fp, fn, tp, 1)

        cells = [
            [(tn, "TN (Verdadero Negativo)"), (fp, "FP (Falso Positivo)")],
            [(fn, "FN (Falso Negativo)"), (tp, "TP (Verdadero Positivo)")],
        ]

        def blue_shade(value: int) -> Tuple[int, int, int]:
            ratio = value / max_val
            # Interpolación suave entre azul muy claro (#eaf2fb) y azul oscuro (#164c8c)
            r = int(234 - ratio * (234 - 22))
            g = int(242 - ratio * (242 - 76))
            b = int(251 - ratio * (251 - 140))
            return (r, g, b)

        for r in range(2):
            for c in range(2):
                val, label_text = cells[r][c]
                x0 = grid_left + c * cell_w
                y0 = grid_top + r * cell_h
                x1 = x0 + cell_w
                y1 = y0 + cell_h

                bg = blue_shade(val)
                draw.rectangle([x0, y0, x1, y1], fill=bg, outline=(180, 195, 210), width=2)

                text_color = (255, 255, 255) if (val / max_val) > 0.55 else (20, 33, 61)
                sub_color = (230, 240, 255) if (val / max_val) > 0.55 else (70, 85, 105)

                cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                draw.text((cx, cy - 34), label_text, fill=sub_color, font=font_cell_sub, anchor="mm")
                draw.text((cx, cy + 4), str(val), fill=text_color, font=font_cell_num, anchor="mm")
                draw.text(
                    (cx, cy + 42),
                    f"({val / total * 100:.2f}%)",
                    fill=sub_color,
                    font=font_cell_sub,
                    anchor="mm",
                )

        # Etiquetas de ejes
        draw.text(
            (grid_left + cell_w, grid_top - 48),
            "Clase Predicha",
            fill=(20, 33, 61),
            font=font_axis,
            anchor="mm",
        )
        draw.text(
            (grid_left + cell_w // 2, grid_top - 18),
            "ham (Negativa)",
            fill=(45, 55, 72),
            font=font_tick,
            anchor="mm",
        )
        draw.text(
            (grid_left + cell_w + cell_w // 2, grid_top - 18),
            "spam (Positiva)",
            fill=(45, 55, 72),
            font=font_tick,
            anchor="mm",
        )

        draw.text(
            (68, grid_top + cell_h),
            "Clase\nReal",
            fill=(20, 33, 61),
            font=font_axis,
            anchor="mm",
            align="center",
        )
        draw.text(
            (grid_left - 18, grid_top + cell_h // 2),
            "ham\n(Negativa)",
            fill=(45, 55, 72),
            font=font_tick,
            anchor="rm",
            align="right",
        )
        draw.text(
            (grid_left - 18, grid_top + cell_h + cell_h // 2),
            "spam\n(Positiva)",
            fill=(45, 55, 72),
            font=font_tick,
            anchor="rm",
            align="right",
        )

        # Pie con resumen de métricas
        acc = (tp + tn) / total * 100
        prec = (tp / (tp + fp) * 100) if (tp + fp) else 0.0
        rec = (tp / (tp + fn) * 100) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        draw.text(
            (width // 2, height - 50),
            f"Exactitud: {acc:.2f}%   |   Precisión: {prec:.2f}%   |   Sensibilidad: {rec:.2f}%   |   F1-Score: {f1:.2f}%",
            fill=(30, 45, 70),
            font=font_subtitle,
            anchor="mm",
        )

        img.save(output_path, format="PNG")
        return "pillow"
    except ImportError:
        return "none"


def print_section(title: str) -> None:
    line = "=" * 72
    print(f"\n{line}\n{title}\n{line}")


def main() -> None:
    print_section("PRUEBA 2 - MULTINOMIAL NAÏVE BAYES DESDE CERO (SMS SPAM)")
    print("Integrantes: Lorenzo Lopez y Eloy Prado")
    print(f"Dataset    : {DATASET_PATH}")
    print(f"Parámetros : split=80/20 estratificado, seed={SEED}, alpha={ALPHA}")

    # 1. Carga de datos
    messages, labels = load_sms_dataset(DATASET_PATH)
    total_msgs = len(messages)
    ham_count = labels.count("ham")
    spam_count = labels.count("spam")

    print_section("1. RESUMEN DEL DATASET")
    print(f"Total de mensajes : {total_msgs}")
    print(f"  - ham           : {ham_count} ({ham_count / total_msgs * 100:.2f}%)")
    print(f"  - spam          : {spam_count} ({spam_count / total_msgs * 100:.2f}%)")

    # 2. División estratificada 80% entrenamiento / 20% prueba
    X_train, X_test, y_train, y_test = train_test_split(
        messages, labels, test_size=TEST_SIZE, seed=SEED
    )

    print_section("2. DIVISIÓN ESTRATIFICADA (80% ENTRENAMIENTO / 20% PRUEBA)")
    print(
        f"Entrenamiento : {len(X_train)} mensajes "
        f"(ham={y_train.count('ham')}, spam={y_train.count('spam')})"
    )
    print(
        f"Prueba        : {len(X_test)} mensajes "
        f"(ham={y_test.count('ham')}, spam={y_test.count('spam')})"
    )

    # 3. Entrenamiento del modelo
    model = MultinomialNaiveBayes(alpha=ALPHA)
    model.fit(X_train, y_train)

    print_section("3. PARÁMETROS APRENDIDOS EN ENTRENAMIENTO")
    print(f"Tamaño del vocabulario |V| : {model.vocab_size_} palabras únicas")
    for cls in model.classes_:
        print(
            f"Clase '{cls:<4}' -> "
            f"P({cls}) = {model.class_priors_[cls]:.4f} "
            f"(log P = {model.class_log_priors_[cls]:.4f}) | "
            f"Total tokens = {model.total_words_per_class_[cls]}"
        )

    # 4. Predicción y evaluación en el conjunto de prueba
    y_pred = model.predict(X_test)
    metrics = evaluate_classification(
        y_test, y_pred, positive_label="spam", negative_label="ham"
    )
    cm = metrics["confusion_matrix"]

    print_section("4. EVALUACIÓN EN CONJUNTO DE PRUEBA (CLASE POSITIVA: 'spam')")
    print("Matriz de Confusión:")
    print("                      Predicho: ham   Predicho: spam")
    print(f"  Real: ham           {cm['tn']:>13}   {cm['fp']:>14}")
    print(f"  Real: spam          {cm['fn']:>13}   {cm['tp']:>14}")
    print()
    print(f"  Verdaderos Positivos (TP) : {cm['tp']}")
    print(f"  Verdaderos Negativos (TN) : {cm['tn']}")
    print(f"  Falsos Positivos     (FP) : {cm['fp']}")
    print(f"  Falsos Negativos     (FN) : {cm['fn']}")
    print()
    print("Métricas de Desempeño:")
    print(f"  Exactitud (Accuracy)      : {metrics['accuracy'] * 100:.2f}% ({metrics['accuracy']:.4f})")
    print(f"  Tasa de Error             : {metrics['error_rate'] * 100:.2f}% ({metrics['error_rate']:.4f})")
    print(f"  Precisión (Precision)     : {metrics['precision'] * 100:.2f}% ({metrics['precision']:.4f})")
    print(f"  Sensibilidad (Recall)     : {metrics['recall'] * 100:.2f}% ({metrics['recall']:.4f})")
    print(f"  F1-Score                  : {metrics['f1_score'] * 100:.2f}% ({metrics['f1_score']:.4f})")

    # Guardar imagen de la matriz de confusión
    backend = save_confusion_matrix_image(cm, CONFUSION_MATRIX_PATH)
    if backend != "none":
        print(f"\nGráfico guardado en: {CONFUSION_MATRIX_PATH} (generado con {backend})")
    else:
        print(
            "\nAviso: ni matplotlib ni Pillow están instalados; se omitió el guardado de la imagen."
        )

    # 5. Top 10 palabras más asociadas a spam y ham
    print_section("5. TOP 10 PALABRAS MÁS ASOCIADAS A CADA CLASE (LOG-RATIO)")
    top_spam = model.get_top_words("spam", "ham", top_n=10)
    top_ham = model.get_top_words("ham", "spam", top_n=10)

    print("Top 10 palabras asociadas a SPAM:")
    print(f"  {'#':<3} {'Palabra':<15} {'Log-Ratio':>10} {'P(w|spam)':>12} {'Conteo(spam)':>14}")
    for idx, (word, log_ratio, prob, count) in enumerate(top_spam, start=1):
        print(f"  {idx:<3} {word:<15} {log_ratio:>10.4f} {prob:>12.6f} {count:>14}")

    print("\nTop 10 palabras asociadas a HAM:")
    print(f"  {'#':<3} {'Palabra':<15} {'Log-Ratio':>10} {'P(w|ham)':>12} {'Conteo(ham)':>14}")
    for idx, (word, log_ratio, prob, count) in enumerate(top_ham, start=1):
        print(f"  {idx:<3} {word:<15} {log_ratio:>10.4f} {prob:>12.6f} {count:>14}")

    # 6. Demostración práctica con 4 mensajes nuevos
    print_section("6. DEMOSTRACIÓN PRÁCTICA CON MENSAJES NUEVOS")
    demo_messages = [
        (
            "Ejemplo 1 (esperado: spam)",
            "CONGRATULATIONS! You have won a FREE cash prize of $1000. Call 0800123456 now to claim your urgent reward!",
        ),
        (
            "Ejemplo 2 (esperado: spam)",
            "URGENT! Your mobile number has been selected for a free Nokia ringtone. Text WIN to 87121 to claim now!",
        ),
        (
            "Ejemplo 3 (esperado: ham)",
            "Hey, are we still meeting at the library after class to finish our data mining report?",
        ),
        (
            "Ejemplo 4 (esperado: ham)",
            "I will be home in 15 minutes, please let me know if you need anything from the store.",
        ),
    ]

    demo_texts = [text for _, text in demo_messages]
    demo_log_scores = model.predict_proba_log(demo_texts)
    demo_preds = model.predict(demo_texts)

    for (tag, text), scores, pred in zip(demo_messages, demo_log_scores, demo_preds):
        tokens = model.tokenize(text)
        known_tokens = [t for t in tokens if t in model.vocabulary_]
        print(f"\n[{tag}]")
        print(f"  Mensaje        : \"{text}\"")
        print(f"  Tokens en V    : {len(known_tokens)}/{len(tokens)} -> {known_tokens}")
        print(f"  log P(ham|x)   : {scores['ham']:.4f}")
        print(f"  log P(spam|x)  : {scores['spam']:.4f}")
        print(f"  Predicción     : {pred.upper()} (diferencia = {abs(scores['spam'] - scores['ham']):.4f})")


if __name__ == "__main__":
    main()
