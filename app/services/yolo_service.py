from ultralytics import YOLO
import os
from PIL import Image
from io import BytesIO
from app.core.utils.yolo_describer import YoloDescriber

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")


class YoloService:
    def __init__(
        self, model_path: str = os.path.join(ASSETS_DIR, "yolo", "yolo12_best.pt")
    ):
        self.model = YOLO(model_path)
        self.class_names = self.model.names  # <- auto-load class names
        print(self.class_names)
        self.describer = YoloDescriber(self.class_names)

    def detect_objects(self, image: Image):
        results = self.model(image, conf=0.6)
        detections = []
        for result in results:
            h, w = result.orig_shape
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                bbox = [x1, y1, x2, y2]
                detections.append(
                    {
                        "class": int(box.cls[0]),
                        "confidence": float(box.conf[0]),
                        "bbox": bbox,
                        "image_w": w,
                        "image_h": h,
                        "pos": self._get_position(bbox, w),  # <-- add this
                        "dist": self._get_distance(bbox, h),  # <-- add this
                    }
                )
        return detections

    def _get_position(self, bbox, img_w):
        """Map bbox center → left/center/right."""
        x1, _, x2, _ = bbox
        x_center = (x1 + x2) / 2.0
        rel_x = x_center / img_w
        if rel_x < 0.33:
            return "to your left"
        elif rel_x < 0.66:
            return "ahead"
        else:
            return "to your right"

    def _get_distance(self, bbox, img_h):
        """Estimate distance from bbox height."""
        _, y1, _, y2 = bbox
        bbox_h = y2 - y1
        rel_h = bbox_h / img_h
        if rel_h > 0.5:
            return "very close"
        elif rel_h > 0.25:
            return "a few steps away"
        else:
            return "far away"

    async def generate_description(self, image_bytes, mode="raw") -> str:
        image = Image.open(BytesIO(image_bytes))
        detections = self.detect_objects(image)
        return self.describer.generate_response(detections, mode=mode)


if __name__ == "__main__":
    import sys, asyncio

    async def main():
        service = YoloService()

        # test image path (replace with your own image file)
        img_path = os.path.join((ASSETS_DIR), "images", "cars_01.jpg")
        if not os.path.exists(img_path):
            print(f"Test image not found at {img_path}")
            sys.exit(1)

        with open(img_path, "rb") as f:

            class DummyFile:
                async def read(self):
                    return f.read()

            result = await service.generate_description(DummyFile(), mode="detailed")
            print("Output:", result)

    asyncio.run(main())
