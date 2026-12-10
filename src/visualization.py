
from PIL import ImageDraw, ImageFont


COLORS = {
    "germinated": "#22C55E",
    "not_germinated": "#EF4444",
}

LABELS = {
    "germinated": "Germinated",
    "not_germinated": "Not germinated",
}


def draw_detections(image, detections, show_labels=True):
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)

    font = ImageFont.load_default()

    for detection in detections:
        x1 = int(detection["x1"])
        y1 = int(detection["y1"])
        x2 = int(detection["x2"])
        y2 = int(detection["y2"])

        class_name = detection["class_name"]
        confidence = detection["confidence"]

        color = COLORS.get(class_name, "#3B82F6")

        draw.rectangle(
            [x1, y1, x2, y2],
            outline=color,
            width=3,
        )

        if show_labels:
            label = (
                f"{LABELS.get(class_name, class_name)} "
                f"{confidence:.2f}"
            )

            bbox = draw.textbbox((x1, y1), label, font=font)

            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]

            label_top = max(0, y1 - text_height - 6)

            draw.rectangle(
                [
                    x1,
                    label_top,
                    x1 + text_width + 8,
                    label_top + text_height + 6,
                ],
                fill=color,
            )

            draw.text(
                (x1 + 4, label_top + 2),
                label,
                fill="white",
                font=font,
            )

    return output
