
import hashlib
import io
import zipfile

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src.model_loader import MODEL_REGISTRY, load_model
from src.detection import detect_seeds
from src.visualization import draw_detections


def create_zip(results):
    """Створення ZIP з усіма обробленими фотографіями."""
    buffer = io.BytesIO()

    with zipfile.ZipFile(
        buffer, "w", zipfile.ZIP_DEFLATED
    ) as archive:

        for index, item in enumerate(results, start=1):
            image_buffer = io.BytesIO()

            item["annotated"].save(
                image_buffer,
                format="PNG",
            )

            archive.writestr(
                f"images/{index:03d}_result.png",
                image_buffer.getvalue(),
            )

    return buffer.getvalue()


def show_batch_detection_page():
    st.header("📁 Пакетне розпізнавання насіння")

    st.write(
        "Завантажте декілька фотографій і виконайте "
        "розпізнавання однією нейромережевою моделлю."
    )

    model_name = st.selectbox(
        "Оберіть модель",
        options=list(MODEL_REGISTRY.keys()),
        key="batch_model",
    )

    confidence = st.slider(
        "Поріг впевненості",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        key="batch_confidence",
    )

    uploaded_files = st.file_uploader(
        "Завантажте фотографії насіння",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch_uploader",
    )

    if not uploaded_files:
        st.session_state.pop("batch_result", None)
        st.info("Завантажте фотографії для початку роботи.")
        return

    st.write(f"Завантажено фотографій: {len(uploaded_files)}")

    # Відстежуємо зміну файлів або параметрів.
    signature = (
        tuple(
            hashlib.sha256(f.getvalue()).hexdigest()
            for f in uploaded_files
        ),
        model_name,
        confidence,
    )

    saved = st.session_state.get("batch_result")

    if saved and saved["signature"] != signature:
        st.session_state.pop("batch_result", None)

    if st.button(
        "🔍 Розпізнати всі фотографії",
        type="primary",
        key="run_batch",
    ):
        progress = st.progress(0)
        status = st.empty()

        results = []
        rows = []

        try:
            model = load_model(model_name)

            for index, uploaded_file in enumerate(
                uploaded_files, start=1
            ):
                status.write(
                    f"Обробка {index}/{len(uploaded_files)}: "
                    f"{uploaded_file.name}"
                )

                image = Image.open(
                    io.BytesIO(uploaded_file.getvalue())
                )
                image = ImageOps.exif_transpose(
                    image
                ).convert("RGB")

                detection = detect_seeds(
                    model,
                    image,
                    confidence=confidence,
                )

                annotated = draw_detections(
                    image,
                    detection["detections"],
                    show_labels=True,
                )

                results.append({
                    "filename": uploaded_file.name,
                    "original": image,
                    "annotated": annotated,
                    "detection": detection,
                })

                rows.append({
                    "Файл": uploaded_file.name,
                    "Усього": detection["total"],
                    "Пророслих": detection["germinated"],
                    "Непророслих": detection["not_germinated"],
                    "Частка пророслих (%)": round(
                        detection["germination_rate"], 2
                    ),
                })

                progress.progress(
                    index / len(uploaded_files)
                )

            st.session_state.batch_result = {
                "signature": signature,
                "results": results,
                "df": pd.DataFrame(rows),
            }

            status.success(
                f"Успішно оброблено {len(results)} фотографій!"
            )

        except Exception as error:
            st.session_state.pop("batch_result", None)
            st.error(f"Помилка обробки: {error}")
            st.exception(error)
            return

    saved = st.session_state.get("batch_result")

    if not saved or saved["signature"] != signature:
        return

    results = saved["results"]
    df = saved["df"]

    st.divider()
    st.subheader("Загальна статистика")

    total = int(df["Усього"].sum())
    germinated = int(df["Пророслих"].sum())
    not_germinated = int(df["Непророслих"].sum())

    rate = germinated / total * 100 if total else 0.0

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Усього насінин", total)
    c2.metric("Пророслих", germinated)
    c3.metric("Непророслих", not_germinated)
    c4.metric("Частка пророслих", f"{rate:.1f}%")

    st.caption(
        "Це сума детекцій на всіх фотографіях. "
        "Якщо ті самі насінини присутні на кількох "
        "кадрах, вони враховуються повторно."
    )

    st.subheader("Результати по фотографіях")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Перегляд фотографій")

    for index, item in enumerate(results, start=1):
        with st.expander(
            f"{index}. {item['filename']}"
        ):
            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    item["original"],
                    caption="Оригінал",
                    use_container_width=True,
                )

            with col2:
                st.image(
                    item["annotated"],
                    caption="Результат детекції",
                    use_container_width=True,
                )

    st.subheader("Експорт результатів")

    col_csv, col_zip = st.columns(2)

    with col_csv:
        st.download_button(
            "📊 Завантажити CSV",
            data=df.to_csv(index=False).encode(
                "utf-8-sig"
            ),
            file_name="batch_results.csv",
            mime="text/csv",
        )

    with col_zip:
        st.download_button(
            "📦 Завантажити ZIP",
            data=create_zip(results),
            file_name="batch_detection_images.zip",
            mime="application/zip",
        )
