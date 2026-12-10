
import hashlib

import streamlit as st

from src.model_loader import MODEL_REGISTRY, load_model
from src.time_series import prepare_series, analyze_series
from src.visualization import draw_detections


def show_time_series_page():
    st.header("📈 Аналіз динаміки проростання")

    st.write(
        "Завантажте послідовність фотографій "
        "однієї чашки Петрі для аналізу "
        "динаміки проростання насіння."
    )

    model_name = st.selectbox(
        "Модель",
        options=list(MODEL_REGISTRY.keys()),
        key="series_model",
    )

    interval = st.number_input(
        "Інтервал між кадрами (хв)",
        min_value=1,
        max_value=1440,
        value=30,
        step=5,
    )

    confidence = st.slider(
        "Поріг впевненості",
        0.05, 0.95, 0.25, 0.05,
        key="series_confidence",
    )

    uploaded_files = st.file_uploader(
        "Фотографії часової серії",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="series_uploader",
    )

    if not uploaded_files:
        st.session_state.pop("series_result", None)
        st.info("Завантажте фотографії однієї серії.")
        return

    try:
        frames = prepare_series(uploaded_files)
    except ValueError as error:
        st.session_state.pop("series_result", None)
        st.error(str(error))
        return

    series_id = frames[0]["series_id"]

    st.success(
        f"Серія: {series_id} | "
        f"Кадрів: {len(frames)}"
    )

    signature = (
        tuple(
            (
                f["file"].name,
                hashlib.sha256(
                    f["file"].getvalue()
                ).hexdigest(),
            )
            for f in frames
        ),
        model_name,
        interval,
        confidence,
    )

    saved = st.session_state.get("series_result")

    if saved and saved["signature"] != signature:
        st.session_state.pop("series_result", None)

    if st.button(
        "📊 Аналізувати серію",
        type="primary",
    ):
        progress = st.progress(0)
        status = st.empty()

        def update_progress(current, total):
            progress.progress(current / total)
            status.write(
                f"Оброблено {current}/{total} кадрів"
            )

        try:
            model = load_model(model_name)

            with st.spinner("Аналіз часової серії..."):
                df, results = analyze_series(
                    frames=frames,
                    model=model,
                    interval_minutes=interval,
                    confidence=confidence,
                    progress_callback=update_progress,
                )

            st.session_state.series_result = {
                "signature": signature,
                "df": df,
                "results": results,
            }

            status.success("Аналіз завершено!")

        except Exception as error:
            st.session_state.pop("series_result", None)
            st.error(f"Помилка: {error}")
            st.exception(error)
            return

    saved = st.session_state.get("series_result")

    if not saved or saved["signature"] != signature:
        return

    df = saved["df"]
    results = saved["results"]

    st.divider()
    st.subheader("Динаміка проростання")

    st.line_chart(
        df.set_index("time_hours")[
            ["germinated", "not_germinated"]
        ]
    )

    st.subheader("Частка пророслого насіння")

    st.line_chart(
        df.set_index("time_hours")[
            ["germination_rate"]
        ]
    )

    st.subheader("Таблиця спостережень")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Завантажити часові дані CSV",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{series_id}_time_series.csv",
        mime="text/csv",
    )

    st.subheader("Перегляд кадрів")

    selected_frame = st.selectbox(
        "Оберіть кадр",
        options=range(len(results)),
        format_func=lambda i: results[i]["filename"],
    )

    item = results[selected_frame]

    annotated = draw_detections(
        item["image"],
        item["detection"]["detections"],
    )

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            item["image"],
            caption="Оригінал",
            use_container_width=True,
        )

    with col2:
        st.image(
            annotated,
            caption="Результат детекції",
            use_container_width=True,
        )

    st.metric(
        "Частка пророслого насіння на кадрі",
        f"{item['detection']['germination_rate']:.1f}%",
    )

    st.caption(
        "Графіки показують оцінки стану насіння "
        "на кожному кадрі. Відстеження окремих "
        "насінин і прогнозування майбутнього "
        "проростання ще не реалізовані."
    )
