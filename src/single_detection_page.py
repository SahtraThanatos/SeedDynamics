
import io
import hashlib

import pandas as pd
import streamlit as st
from PIL import Image

from src.model_loader import MODEL_REGISTRY, load_model
from src.detection import detect_seeds
from src.visualization import draw_detections


def show_single_detection_page():


    st.write(
        "Вебзастосунок для автоматичного розпізнавання "
        "пророслого та непророслого насіння."
    )

    # -----------------------------
    # Налаштування
    # -----------------------------

    with st.sidebar:
        st.header("Налаштування")

        model_name = st.selectbox(
            "Модель нейронної мережі",
            options=list(MODEL_REGISTRY.keys()),
        )

        confidence = st.slider(
            "Поріг впевненості",
            min_value=0.05,
            max_value=1.0,
            value=0.25,
            step=0.05,
        )

        show_labels = st.checkbox(
            "Показувати назви класів",
            value=True,
        )

        st.caption(
            "Нижчий поріг дозволяє показувати більше "
            "детекцій, але може збільшити кількість "
            "помилкових спрацьовувань."
        )

    # -----------------------------
    # Завантаження фото
    # -----------------------------

    uploaded_file = st.file_uploader(
        "Завантажте фотографію насіння",
        type=["jpg", "jpeg", "png"],
    )

    if "detection_result" not in st.session_state:
        st.session_state.detection_result = None

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_hash = hashlib.sha256(file_bytes).hexdigest()

        image = Image.open(
            io.BytesIO(file_bytes)
        ).convert("RGB")

        current_settings = (
            file_hash,
            model_name,
            confidence,
        )

        # Результат іншого фото або інших параметрів
        # не показуємо як актуальний.
        saved = st.session_state.detection_result

        if saved is not None and saved["settings"] != current_settings:
            st.session_state.detection_result = None

        st.subheader("Завантажене зображення")

        st.image(
            image,
            caption="Оригінальне зображення",
            use_container_width=True,
        )

        if st.button(
            "🔍 Запустити розпізнавання",
            type="primary",
        ):
            try:
                with st.spinner("Виконується розпізнавання..."):
                    model = load_model(model_name)

                    result = detect_seeds(
                        model,
                        image,
                        confidence=confidence,
                    )

                    st.session_state.detection_result = {
                        "settings": current_settings,
                        "result": result,
                    }

            except Exception as error:
                st.session_state.detection_result = None
                st.error(f"Помилка розпізнавання: {error}")
                st.exception(error)

        # -----------------------------
        # Результати
        # -----------------------------

        saved = st.session_state.detection_result

        if saved is not None and saved["settings"] == current_settings:
            result = saved["result"]

            annotated = draw_detections(
                image,
                result["detections"],
                show_labels=show_labels,
            )

            st.divider()
            st.subheader("Результати розпізнавання")

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    image,
                    caption="Оригінал",
                    use_container_width=True,
                )

            with col2:
                st.image(
                    annotated,
                    caption="Розпізнане насіння",
                    use_container_width=True,
                )

            st.subheader("Статистика")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Усього насінин", result["total"])
            c2.metric("Пророслих", result["germinated"])
            c3.metric("Непророслих", result["not_germinated"])
            c4.metric(
                "Частка пророслих",
                f"{result['germination_rate']:.1f}%",
            )

            st.caption(
                "Частка пророслих обчислена серед "
                "виявлених моделлю насінин."
            )

            st.subheader("Детальна інформація")

            df = pd.DataFrame(result["detections"])

            if not df.empty:
                st.dataframe(df, use_container_width=True)
            else:
                st.info("Насіння не виявлено.")

            # -----------------------------
            # Завантаження результатів
            # -----------------------------

            st.subheader("Збереження результатів")

            buffer = io.BytesIO()
            annotated.save(buffer, format="PNG")

            col_img, col_csv = st.columns(2)

            with col_img:
                st.download_button(
                    "Завантажити зображення",
                    data=buffer.getvalue(),
                    file_name="germination_result.png",
                    mime="image/png",
                )

            with col_csv:
                st.download_button(
                    "Завантажити CSV",
                    data=df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="germination_detections.csv",
                    mime="text/csv",
                )

    else:
        st.session_state.detection_result = None
        st.info("Завантажте фотографію для початку роботи.")
