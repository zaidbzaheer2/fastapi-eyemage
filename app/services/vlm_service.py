import os
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Llava15ChatHandler
from fastapi import Request
from PIL import Image
import base64
from io import BytesIO
import spacy
from ultralytics import YOLOWorld

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")


class VLMService:

    def __init__(self, assets_pathstr: str = ASSETS_DIR):
        model_file = os.path.join(
            assets_pathstr, "models/mobile-vlm/ggml-model-q4_k.gguf"
        )
        mmproj_file = os.path.join(
            assets_pathstr, "models/mobile-vlm/mmproj-model-f16.gguf"
        )

        chat_handler = Llava15ChatHandler(clip_model_path=mmproj_file, verbose=False)

        self.nlp = spacy.load("en_core_web_sm")
        #             os.path.join(assets_pathstr, "models/yolo/yolov8s-world.pt")
        self.yolo = YOLOWorld("yolov8x-world.pt")

        self.llm = Llama(
            model_path=model_file,
            chat_handler=chat_handler,
            n_ctx=4096,
            verbose=True,
            n_threads=8,
            n_batch=512,
        )

    async def generate_response(self, prompt, image):
        image_bytes = await image.read()
        image_base64 = self._b64(image_bytes)
        messages = [
            {
                "role": "system",
                "content": "You are an AI assistant that describes ONLY what is clearly visible in the image. Do not guess, speculate, or mention objects that are not certain. If unsure, respond with 'not visible'.",
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"{prompt} Please provide a detailed but concise answer.",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                    },
                ],
            },
        ]
        response = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=512,
            temperature=0.2,
            repeat_penalty=1.2,
            frequency_penalty=0.1,
            presence_penalty=0.1,
            stop=["100%", "\n\n", "User:", "Assistant:"],
            top_p=0.8,
            top_k=30,
        )
        response = response["choices"][0]["message"]["content"]
        candidate_labels = self._extract_nouns(response)
        print(candidate_labels)
        self.yolo.set_classes(candidate_labels)
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        predictions = self.yolo.predict(source=img, conf=0.5)
        objects_found = self._get_detections(predictions)
        obj_str = ", ".join(
            [f"{count}x {name}" for name, count in objects_found.items()]
        )
        messages.pop()
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"User says: '{response}'. Remove any characters from user's input that are not fit for a natural language response. Make the response more precise by only including the objects that are present in the image. The image contains: {obj_str}.",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                    },
                ],
            }
        )
        response = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=512,
            temperature=0.2,
            repeat_penalty=1.2,
            frequency_penalty=0.1,
            presence_penalty=0.1,
            stop=["100%", "\n\n", "User:", "Assistant:"],
            top_p=0.8,
            top_k=30,
        )
        response = response["choices"][0]["message"]["content"]
        print(response)
        return response

    def _b64(self, image_bytes: bytes) -> str:
        with Image.open(BytesIO(image_bytes)) as img:
            if img.mode != "RGB":
                img = img.convert("RGB")

            buffered = BytesIO()
            img.save(buffered, format="JPEG")
            return base64.b64encode(buffered.getvalue()).decode("utf-8")

    def _extract_nouns(self, text):
        doc = self.nlp(text)
        nouns = []
        for token in doc:
            if token.pos_ in {"NOUN", "PROPN"}:
                lemma = token.lemma_.lower()
                nouns.append(lemma)
        return list(set(nouns))

    def _get_detections(self, results):
        detections = {}
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                cls_name = r.names[cls_id]
                detections[cls_name] = detections.get(cls_name, 0) + 1
        return detections


def get_vlm_service(request: Request) -> VLMService:
    return request.app.state.vlm_service


if __name__ == "__main__":
    import sys, asyncio

    async def main():
        # init service
        service = VLMService()

        # test image path (replace with your own image file)
        img_path = os.path.join(os.path.dirname(BASE_DIR), "image.png")
        if not os.path.exists(img_path):
            print(f"Test image not found at {img_path}")
            sys.exit(1)

        with open(img_path, "rb") as f:

            class DummyFile:
                async def read(self):
                    return f.read()

            # run test prompt
            result = await service.generate_response(
                "Explain what's in this image", DummyFile()
            )
            print("VLM Output:", result)

    asyncio.run(main())
