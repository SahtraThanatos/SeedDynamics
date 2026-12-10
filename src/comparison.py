
from time import perf_counter

import pandas as pd

from src.model_loader import load_model
from src.detection import detect_seeds


def compare_models(image, model_names, confidence=0.25):
    """
    Порівняння декількох моделей на одному зображенні.

    Повертає:
    - таблицю зі статистикою;
    - результати детекції кожної моделі.
    """

    comparison_rows = []
    detection_results = {}

    for model_name in model_names:
        model = load_model(model_name)

        # Прогрів моделі, щоб час першого запуску
        # менше впливав на порівняння.
        detect_seeds(model, image, confidence)

        start_time = perf_counter()

        result = detect_seeds(
            model=model,
            image=image,
            confidence=confidence,
        )

        elapsed = perf_counter() - start_time

        detection_results[model_name] = result

        comparison_rows.append({
            "Модель": model_name,
            "Усього": result["total"],
            "Пророслих": result["germinated"],
            "Непророслих": result["not_germinated"],
            "Частка пророслих (%)": round(
                result["germination_rate"], 2
            ),
            "Час детекції (с)": round(elapsed, 3),
        })

    comparison_df = pd.DataFrame(comparison_rows)

    return comparison_df, detection_results
