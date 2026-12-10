
import numpy as np


class FasterRCNN:
    def __init__(self, model_path):
        import tensorflow as tf

        self.graph = tf.Graph()

        graph_def = tf.compat.v1.GraphDef()

        with tf.io.gfile.GFile(str(model_path), "rb") as file:
            graph_def.ParseFromString(file.read())

        with self.graph.as_default():
            tf.import_graph_def(graph_def, name="")

        config = tf.compat.v1.ConfigProto(
            device_count={"GPU": 0},
            allow_soft_placement=True,
        )

        self.session = tf.compat.v1.Session(
            graph=self.graph,
            config=config,
        )

        self.input_tensor = self.graph.get_tensor_by_name(
            "image_tensor:0"
        )

        self.output_tensors = {
            name: self.graph.get_tensor_by_name(name + ":0")
            for name in [
                "detection_boxes",
                "detection_scores",
                "detection_classes",
                "num_detections",
            ]
        }

        # Відповідність класів оригінального датасету
        self.class_map = {
            1: (1, "not_germinated"),
            2: (0, "germinated"),
        }

    def detect(self, image, confidence=0.25):
        image = image.convert("RGB")

        width, height = image.size

        image_array = np.asarray(image, dtype=np.uint8)
        image_batch = np.expand_dims(image_array, axis=0)

        results = self.session.run(
            self.output_tensors,
            feed_dict={
                self.input_tensor: image_batch
            },
        )

        boxes = results["detection_boxes"][0]
        scores = results["detection_scores"][0]
        classes = results["detection_classes"][0]

        count = int(results["num_detections"][0])

        detections = []

        for i in range(count):
            score = float(scores[i])

            if score < confidence:
                continue

            original_class = int(classes[i])

            if original_class not in self.class_map:
                continue

            class_id, class_name = self.class_map[
                original_class
            ]

            ymin, xmin, ymax, xmax = np.clip(
                boxes[i], 0, 1
            )

            detections.append({
                "class_id": class_id,
                "class_name": class_name,
                "confidence": score,
                "x1": float(xmin * width),
                "y1": float(ymin * height),
                "x2": float(xmax * width),
                "y2": float(ymax * height),
            })

        return detections

    def close(self):
        self.session.close()
