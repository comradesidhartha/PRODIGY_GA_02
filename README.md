# PRODIGY_GA_02
Utilize pre-trained generative models like DALL-E-mini or Stable Diffusion to create images from text prompts.    Ref:  #1   #2   #3   #4

import os
import torch
import gradio as gr

from datetime import datetime
from diffusers import StableDiffusionPipeline
from PIL import Image

# ============================================
# AI TEXT TO IMAGE GENERATOR
# Stable Diffusion + Python + Gradio
# ============================================

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"

OUTPUT_DIR = "generated_images"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Detect available hardware
if torch.cuda.is_available():
    DEVICE = "cuda"
    DTYPE = torch.float16
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = "mps"
    DTYPE = torch.float32
else:
    DEVICE = "cpu"
    DTYPE = torch.float32

print("Device:", DEVICE)

# ============================================
# LOAD PRETRAINED MODEL
# ============================================

print("Loading Stable Diffusion model...")

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=DTYPE,
    use_safetensors=True
)

pipe = pipe.to(DEVICE)

# Memory optimization
if DEVICE == "cuda":
    pipe.enable_attention_slicing()

print("Model loaded successfully!")

# ============================================
# IMAGE GENERATION FUNCTION
# ============================================

def generate_image(
    prompt,
    negative_prompt,
    steps,
    guidance,
    width,
    height,
    seed
):

    if not prompt.strip():
        raise gr.Error("Please enter a text prompt.")

    try:

        # Set random seed
        generator = torch.Generator(
            device=DEVICE
        ).manual_seed(int(seed))

        # Generate image
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=int(steps),
            guidance_scale=float(guidance),
            width=int(width),
            height=int(height),
            generator=generator
        )

        image = result.images[0]

        # Save generated image
        filename = datetime.now().strftime(
            "image_%Y%m%d_%H%M%S_%f.png"
        )

        filepath = os.path.join(
            OUTPUT_DIR,
            filename
        )

        image.save(filepath)

        print("Image saved:", filepath)

        return image, filepath

    except Exception as error:

        raise gr.Error(
            f"Image generation failed: {error}"
        )


# ============================================
# GRADIO USER INTERFACE
# ============================================

with gr.Blocks(theme=gr.themes.Soft()) as demo:

    gr.Markdown(
        """
        # AI Text-to-Image Generator

        ### Generate AI images from natural language prompts

        Powered by Stable Diffusion and Hugging Face.
        """
    )

    with gr.Row():

        with gr.Column():

            prompt = gr.Textbox(
                label="Enter Your Text Prompt",
                placeholder="A futuristic city at sunset, cinematic lighting, 4K...",
                lines=4
            )

            negative_prompt = gr.Textbox(
                label="Negative Prompt",
                placeholder="blurry, low quality, distorted, bad anatomy",
                lines=2
            )

            steps = gr.Slider(
                minimum=10,
                maximum=60,
                value=30,
                step=5,
                label="Inference Steps"
            )

            guidance = gr.Slider(
                minimum=1,
                maximum=15,
                value=7.5,
                step=0.5,
                label="Guidance Scale"
            )

            width = gr.Dropdown(
                choices=[512, 640, 768],
                value=512,
                label="Image Width"
            )

            height = gr.Dropdown(
                choices=[512, 640, 768],
                value=512,
                label="Image Height"
            )

            seed = gr.Number(
                value=42,
                precision=0,
                label="Random Seed"
            )

            generate_btn = gr.Button(
                "Generate Image",
                variant="primary"
            )

        with gr.Column():

            output_image = gr.Image(
                label="Generated AI Image",
                type="pil"
            )

            download_file = gr.File(
                label="Download Generated Image"
            )

    generate_btn.click(
        fn=generate_image,
        inputs=[
            prompt,
            negative_prompt,
            steps,
            guidance,
            width,
            height,
            seed
        ],
        outputs=[
            output_image,
            download_file
        ]
    )

    gr.Markdown(
        """
        ---
        **Technology:** Python | PyTorch | Stable Diffusion |
        Hugging Face Diffusers | Gradio

        **Project:** AI-Based Text-to-Image Generation
        """
    )


# ============================================
# START APPLICATION
# ============================================

if __name__ == "__main__":

    print("Starting AI Image Generator...")

    demo.launch()
