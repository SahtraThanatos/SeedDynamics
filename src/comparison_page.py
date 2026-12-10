
import hashlib
import io

import streamlit as st
from PIL import Image

from src.model_loader import MODEL_REGISTRY
from src.comparison import compare_models
from src.visualization import draw_detections


def show_comparison_page():
    st.header("Порівняння нейромережевих моделей")

    st.write(
        "Оберіть моделі для порівняння "
        "на одному зображенні насіння."
    )

    model_names = st.multiselect(
        "Моделі",
        options=list(MODEL_REGISTRY.keys()),
        default=list(MODEL_REGISTRY.keys())[:3],
    )

    confidence = st.slider(
        "Поріг впевненості",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        key="comparison_confidence",
    )

    uploaded_file = st.file_uploader(
        "Завантажте фотографію",
        type=["jpg", "jpeg", "png"],
        key="comparison_uploader",
    )

    if uploaded_file is None:
        st.info("Завантажте фотографію для порівняння.")
        return

    file_bytes = uploaded_file.getvalue()

    image = Image.open(
        io.BytesIO(file_bytes)
    ).convert("RGB")

    st.image(
        image,
        caption="Оригінальне зображення",
        use_container_width=True,
    )

    current_settings = (
        hashlib.sha256(file_bytes).hexdigest(),
        tuple(model_names),
        confidence,
    )

    saved = st.session_state.get("comparison_result")

    if saved is not None:
        if saved["settings"] != current_settings:
            st.session_state.comparison_result = None

    if st.button(
        "Порівняти моделі",
        type="primary",
        disabled=len(model_names) < 2,
    ):
        try:
            with st.spinner("Виконується порівняння..."):
                df, results = compare_models(
                    image,
                    model_names,
                    confidence,
                )

            st.session_state.comparison_result = {
                "settings": current_settings,
                "df": df,
                "results": results,
            }

        except Exception as error:
            st.session_state.comparison_result = None
            st.error(f"Помилка порівняння: {error}")
            st.exception(error)

    saved = st.session_state.get("comparison_result")

    if saved is None:
        return

    if saved["settings"] != current_settings:
        return

    df = saved["df"]
    results = saved["results"]

    st.divider()
    st.subheader("Порівняльна таблиця")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Завантажити порівняння CSV",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name="models_comparison.csv",
        mime="text/csv",
    )

    st.subheader("Результати кожної моделі")

    for model_name, result in results.items():
        with st.expander(model_name, expanded=True):
            annotated = draw_detections(
                image,
                result["detections"],
                show_labels=True,
            )

            col1, col2 = st.columns([2, 1])

            with col1:
                st.image(
                    annotated,
                    use_container_width=True,
                )

            with col2:
                st.metric(
                    "Усього насінин",
                    result["total"],
                )

                st.metric(
                    "Пророслих",
                    result["germinated"],
                )

                st.metric(
                    "Непророслих",
                    result["not_germinated"],
                )

                st.metric(
                    "Частка пророслих",
                    f"{result['germination_rate']:.1f}%",
                )
