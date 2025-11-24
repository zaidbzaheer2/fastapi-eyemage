import os
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Llava15ChatHandler
from fastapi import Request
from app.core.utils.b64 import b64_encode
from app.services.yolo_service import YoloService


BASE_DIR = os.path.dirname(os.path.dirname(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")


class LLMService:
    def __init__(self, assets_pathstr: str = ASSETS_DIR):
        model_file = os.path.join(assets_pathstr, "models/qwen/Qwen3-0.6B-Q4_K_M.gguf")
        self.llm = Llama(
            model_path=model_file,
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

        # image_base64 = b64_encode(image_bytes)
        prompt = f"You're an AI Navigation assistant for visually impaired. You use the raw information provided you to you and summarize it and interpret it meaningfuly in a concise and precise response in the form of a short paragraph so that users have no issues reading it quickly. Summarize this info: {detection_desc}"
        messages = [{"role": "user", "content": prompt}]

        response = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=512,
            temperature=0.2,
        )
        response = response["choices"][0]["message"]["content"]
        return response

def get_llm_service(request: Request) -> LLMService:
    return request.app.state.llm_service


if __name__ == "__main__":
    import sys, asyncio

    async def main():
        # init service
        service = LLMService()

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
            result = await service.generate_response()
            print("VLM Output:", result)

    asyncio.run(main())
