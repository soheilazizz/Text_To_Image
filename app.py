import os
import random
import numpy as np
import base64
import io

import gradio as gr
from openai import OpenAI
from PIL import Image

# ==========================
# ⚙️ تنظیم API کلاینت
# ==========================
# ⚠️ API_KEY رو به‌صورت Secret تو Settings بذار،
# اسم متغیر: AVALAI_API_KEY
API_KEY = os.getenv("AVALAI_API_KEY")
if API_KEY is None:
    raise RuntimeError("متغیر محیطی AVALAI_API_KEY تنظیم نشده است. آن را در Settings > Variables & secrets اضافه کن.")

client = OpenAI(
    base_url="https://api.avalai.ir/v1",
    api_key=API_KEY,
)

MAX_SEED = np.iinfo(np.int32).max
MAX_IMAGE_SIZE = 1024  # اینجا فقط برای UI استفاده می‌شود، نه خود API

# ==========================
# 🎨 تابع infer مطابق تمپلت
# ==========================
def infer(
    prompt,
    negative_prompt,
    seed,
    randomize_seed,
    width,
    height,
    guidance_scale,
    num_inference_steps,
    progress=gr.Progress(track_tqdm=True),
):
    """
    از نظر امضای تابع، همونه که تمپلت می‌خواست.
    اما چون Avalai مثل SDXL لوکال نیست، خیلی از پارامترها عملاً استفاده نمی‌شن:
    - width, height, guidance_scale, num_inference_steps در API استاندارد gpt-image-1 نقشی ندارن.
    - negative_prompt رو به‌صورت متنی به prompt اضافه می‌کنیم (هک ساده).
    """

    if randomize_seed:
        seed = random.randint(0, MAX_SEED)

    # ساختن پرامپت نهایی
    final_prompt = prompt or ""
    if negative_prompt:
        final_prompt += f". Avoid: {negative_prompt}"

    if not final_prompt.strip():
        raise gr.Error("لطفاً یک پرامپت وارد کن.")

    try:
        # فراخوانی Avalai (OpenAI-compatible)
        response = client.images.generate(
            model="gpt-image-1",          # اگر مدل دیگه‌ای داری، این‌جا عوض کن
            prompt=final_prompt,
            size="1024x1024",             # برای سادگی ثابت؛ width/height استفاده نمی‌شود
            n=1,
            response_format="b64_json",
        )

        image_b64 = response.data[0].b64_json
        image_bytes = base64.b64decode(image_b64)
        image = Image.open(io.BytesIO(image_bytes))

        return image, seed

    except Exception as e:
        raise gr.Error(f"خطا در تولید تصویر: {e}")


# ==========================
# 🎛️ UI تمپلت (تقریباً دست‌نخورده)
# ==========================
examples = [
    "Astronaut in a jungle, cold color palette, muted colors, detailed, 8k",
    "An astronaut riding a green horse",
    "A delicious ceviche cheesecake slice",
]

css = """
#col-container {
    margin: 0 auto;
    max-width: 640px;
}
"""

with gr.Blocks(css=css) as demo:
    with gr.Column(elem_id="col-container"):
        gr.Markdown(" # Text-to-Image Gradio Template (Avalai backend)")

        with gr.Row():
            prompt = gr.Text(
                label="Prompt",
                show_label=False,
                max_lines=1,
                placeholder="Enter your prompt",
                container=False,
            )

            run_button = gr.Button("Run", scale=0, variant="primary")

        result = gr.Image(label="Result", show_label=False)

        with gr.Accordion("Advanced Settings", open=False):
            negative_prompt = gr.Text(
                label="Negative prompt",
                max_lines=1,
                placeholder="Enter a negative prompt",
                visible=True,  # اگر نمی‌خوایش می‌تونی False کنی
            )

            seed = gr.Slider(
                label="Seed (صرفاً برای ثبت)",
                minimum=0,
                maximum=MAX_SEED,
                step=1,
                value=0,
            )

            randomize_seed = gr.Checkbox(label="Randomize seed", value=True)

            with gr.Row():
                width = gr.Slider(
                    label="Width (UI-only, روی مدل اثری ندارد)",
                    minimum=256,
                    maximum=MAX_IMAGE_SIZE,
                    step=32,
                    value=1024,
                )

                height = gr.Slider(
                    label="Height (UI-only, روی مدل اثری ندارد)",
                    minimum=256,
                    maximum=MAX_IMAGE_SIZE,
                    step=32,
                    value=1024,
                )

            with gr.Row():
                guidance_scale = gr.Slider(
                    label="Guidance scale (ignored)",
                    minimum=0.0,
                    maximum=10.0,
                    step=0.1,
                    value=0.0,
                )

                num_inference_steps = gr.Slider(
                    label="Number of inference steps (ignored)",
                    minimum=1,
                    maximum=50,
                    step=1,
                    value=2,
                )

        gr.Examples(examples=examples, inputs=[prompt])
    gr.on(
        triggers=[run_button.click, prompt.submit],
        fn=infer,
        inputs=[
            prompt,
            negative_prompt,
            seed,
            randomize_seed,
            width,
            height,
            guidance_scale,
            num_inference_steps,
        ],
        outputs=[result, seed],
    )

if __name__ == "__main__":
    demo.launch()
