
import io
import re
import threading

import torch
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from transformers import AutoModel, AutoTokenizer, AutoProcessor


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_ID = "nvidia/LocateAnything-3B"

HOST = "0.0.0.0"
PORT = 8080

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if DEVICE == "cuda":
    DTYPE = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )
else:
    DTYPE = torch.float32


# ============================================================
# MODEL
# ============================================================

class LocateAnything:

    def __init__(self):

        print(f"Loading {MODEL_ID} on {DEVICE}...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            trust_remote_code=True
        )

        self.processor = AutoProcessor.from_pretrained(
            MODEL_ID,
            trust_remote_code=True
        )

        self.model = AutoModel.from_pretrained(
            MODEL_ID,
            torch_dtype=DTYPE,
            trust_remote_code=True
        ).to(DEVICE).eval()

        print("Model loaded successfully.")

    @torch.inference_mode()
    def detect(self, image, category):

        prompt = (
            "Locate all the instances that matches the following "
            f"description: {category}."
        )

        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt}
            ]
        }]

        text = self.processor.py_apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        images, videos = self.processor.process_vision_info(
            messages
        )

        inputs = self.processor(
            text=[text],
            images=images,
            videos=videos,
            return_tensors="pt"
        ).to(DEVICE)
#convert everything to tensors ^
        output = self.model.generate(
            pixel_values=inputs["pixel_values"].to(DTYPE),
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            image_grid_hws=inputs.get("image_grid_hws", None),
            tokenizer=self.tokenizer,
            max_new_tokens=2048,
            use_cache=True,
            generation_mode="hybrid",
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
            verbose=False
        )

        answer = output[0] if isinstance(output, tuple) else output

        return self.parse_boxes(
            answer,
            image.width,
            image.height
        )
#we want coordinates of the boxes 
    @staticmethod
    def parse_boxes(answer, width, height):

        boxes = []
#define a regular expression pattern to match the box coordinates in the answer string
        pattern = r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>"

        for match in re.finditer(pattern, str(answer)):

            x1, y1, x2, y2 = map(int, match.groups())

            boxes.append([
                x1 / 1000 * width,
                y1 / 1000 * height,
                x2 / 1000 * width,
                y2 / 1000 * height
            ])

        return boxes


# ============================================================
# FASTAPI SERVER
# ============================================================

app = FastAPI(title="LocateAnything Inference Server")

detector = None

# Prevent simultaneous generation on the same model instance.
inference_lock = threading.Lock()

#this register a function to run when the app starts up 
@app.on_event("startup")
def load_model():

    global detector

    detector = LocateAnything()


@app.get("/")
def health():

    return {
        "status": "running",
        "model": MODEL_ID,
        "device": DEVICE
    }


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    categories: str = Form(...)
):

    if detector is None:
        raise HTTPException(503, "Model is not loaded.")

    category_list = [
        c.strip() for c in categories.split(",") if c.strip()
    ]

    if not category_list:
        raise HTTPException(400, "No categories provided.")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Invalid image.")

    results = []

    try:
        with inference_lock:

            for category in category_list:

                boxes = detector.detect(image, category)

                for box in boxes:

                    x1, y1, x2, y2 = box

                    if x2 <= x1 or y2 <= y1:
                        continue

                    results.append({
                        "label": category,
                        "bbox": box
                    })

    except Exception as e:
        raise HTTPException(500, str(e))

    return {
        "width": image.width,
        "height": image.height,
        "detections": results
    }


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host=HOST,
        port=PORT
    )

