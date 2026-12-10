
import re
from pathlib import Path

import pandas as pd

from src.detection import detect_seeds


def parse_filename(filename):
    """
    Наприклад:
    pg1_6_img001.jpg

    series_id = pg1_6
    frame_number = 1
    """
    match = re.fullmatch(
        r"(.+)_img(\d+)\.(jpg|jpeg|png)",
        Path(filename).name,
        flags=re.IGNORECASE,
    )

    if not match:
        raise ValueError(
            f"Невірний формат назви: {filename}"
        )

    return match.group(1), int(match.group(2))


def prepare_series(uploaded_files):
    """
    Перевіряє, що всі фотографії належать
    одній серії, та сортує їх за номером.
    """
    frames = []

    for uploaded_file in uploaded_files:
        series_id, frame_number = parse_filename(
            uploaded_file.name
        )

        frames.append({
            "file": uploaded_file,
            "series_id": series_id,
            "frame_number": frame_number,
        })

    if not frames:
        raise ValueError("Не завантажено фотографій.")

    series_ids = {f["series_id"] for f in frames}

    if len(series_ids) != 1:
        raise ValueError(
            "Завантажені фотографії належать "
            "різним часовим серіям."
        )

    frame_numbers = [f["frame_number"] for f in frames]

    if len(frame_numbers) != len(set(frame_numbers)):
        raise ValueError(
            "У серії є повторювані номери кадрів."
        )

    return sorted(
        frames,
        key=lambda item: item["frame_number"],
    )


def analyze_series(
    frames,
    model,
    interval_minutes=30,
    confidence=0.25,
    progress_callback=None,
):
    """
    Аналізує послідовність фотографій.

    Час визначається за номером кадру
    відносно першого завантаженого кадру.
    """
    from io import BytesIO
    from PIL import Image, ImageOps

    rows = []
    results = []

    first_frame = frames[0]["frame_number"]

    for index, frame in enumerate(frames, start=1):
        image = Image.open(
            BytesIO(frame["file"].getvalue())
        )
        image = ImageOps.exif_transpose(
            image
        ).convert("RGB")

        detection = detect_seeds(
            model,
            image,
            confidence=confidence,
        )

        elapsed_minutes = (
            frame["frame_number"] - first_frame
        ) * interval_minutes

        rows.append({
            "series_id": frame["series_id"],
            "filename": frame["file"].name,
            "frame_number": frame["frame_number"],
            "time_minutes": elapsed_minutes,
            "time_hours": elapsed_minutes / 60,
            "total": detection["total"],
            "germinated": detection["germinated"],
            "not_germinated": detection["not_germinated"],
            "germination_rate": detection["germination_rate"],
        })

        results.append({
            "filename": frame["file"].name,
            "image": image,
            "detection": detection,
        })

        if progress_callback is not None:
            progress_callback(index, len(frames))

    return pd.DataFrame(rows), results
