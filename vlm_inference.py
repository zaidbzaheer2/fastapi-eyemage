from llama_cpp import Llama
from llama_cpp.llama_chat_format import Llava15ChatHandler
import os
from PIL import Image
import base64
from io import BytesIO


MODEL_PATH = "assets/models/mobile-vlm/"

model_file = os.path.join(MODEL_PATH, "ggml-model-q4_k.gguf")
mmproj_file = os.path.join(MODEL_PATH, "mmproj-model-f16.gguf")

chat_handler = Llava15ChatHandler(clip_model_path=mmproj_file, verbose=False)

llm = Llama(
    model_path=model_file,
    chat_handler=chat_handler,
    n_ctx=4096,
    verbose=True,
    n_threads=8,
    n_batch=512,
)

image_path = os.path.abspath("liberty.jpg")
image_url = f"file:///{image_path.replace(os.sep, '/')}"


def encode_image_to_base64(image_path):
    with Image.open(image_path) as img:
        # Convert to RGB if needed
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Convert to base64
        buffered = BytesIO()
        img.save(buffered, format="JPEG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        return img_base64


image_base64 = encode_image_to_base64("image.png")

messages = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "What do you see in this image?"},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
            },
        ],
    }
]

response = llm.create_chat_completion(messages=messages, max_tokens=512)
print(response["choices"][0]["message"]["content"])
