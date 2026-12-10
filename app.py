
import streamlit as st

from src.single_detection_page import show_single_detection_page
from src.comparison_page import show_comparison_page
from src.batch_detection_page import show_batch_detection_page
from src.time_series_page import show_time_series_page


st.set_page_config(
    page_title="Germination Prediction",
    page_icon="🌱",
    layout="wide",
)

st.title("🌱 Germination Prediction")

st.sidebar.header("Навігація")

page = st.sidebar.radio(
    "Режим роботи",
    [
        "Розпізнавання насіння",
        "Порівняння моделей",
        "Пакетне розпізнавання",
        "Аналіз динаміки проростання",
    ],
)

if page == "Розпізнавання насіння":
    show_single_detection_page()

elif page == "Порівняння моделей":
    show_comparison_page()

elif page == "Пакетне розпізнавання":
    show_batch_detection_page()

elif page == "Аналіз динаміки проростання":
    show_time_series_page()
