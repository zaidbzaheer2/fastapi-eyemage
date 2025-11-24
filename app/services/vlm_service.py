import os
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Llava15ChatHandler
from fastapi import Request
from app.core.utils.b64 import b64_encode
from app.services.yolo_service import YoloService

from PIL import Image
import base64
from io import BytesIO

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

        self.llm = Llama(
            model_path=model_file,
            chat_handler=chat_handler,
            n_ctx=4096,
            verbose=True,
            n_threads=8,
            n_batch=512,
        )
        self.yolo_service = YoloService()

    async def generate_response(self, prompt, image):
        image_bytes = await image.read()
        detection_desc = await self.yolo_service.generate_description(
            image_bytes,
            mode="raw",
        )

        image_base64 = b64_encode(image_bytes)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an AI navigation assistant for visually impaired users. "
                    "You always prioritize the structured YOLO detections as your primary evidence. "
                    "Use the image only for context verification. "
                    "If there is a conflict, trust YOLO. "
                    "Highlight hazardous objects with confidence > 70% clearly in the response. "
                    "Keep descriptions concise, factual, and navigationally relevant."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"Here are the YOLO detections:\n{detection_desc}\n\n"
                            f"Task: {prompt}\n\n"
                            "Important: Base your answer primarily on the detections above. "
                            "Do not hallucinate new objects. Only summarize or count from the YOLO list."
                        ),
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
        return response


def get_vlm_service(request: Request) -> VLMService:
    return request.app.state.vlm_service


if __name__ == "__main__":
    import sys, asyncio

    async def main():
        # init service
        service = VLMService()

        # test image path (replace with your own image file)
        img_path = os.path.join(ASSETS_DIR, "images", "cars_01.jpg")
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
