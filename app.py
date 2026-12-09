
import os
import torch
import spaces
import gradio as gr

from diffusers import StableDiffusionPipeline

# Hugging Face model
MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"

# Get token securely from environment
HF_TOKEN = os.getenv("HF_TOKEN")

# Load Stable Diffusion model
pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    token=HF_TOKEN
)

pipe.to("cuda")


# Image generation function
@spaces.GPU(duration=120)
def generate_image(prompt, negative_prompt, steps, guidance):
    if not prompt.strip():
        raise gr.Error("Please enter an image description.")

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=int(steps),
        guidance_scale=float(guidance),
        width=512,
        height=512
    )

    return result.images[0]


# Gradio interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:

    gr.Markdown(
        """
        # AI Image Generator
        ### Generate creative images using Stable Diffusion 1.5
        Enter your imagination and turn it into an image!
        """
    )

    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(
                label="Enter Your Prompt",
                placeholder="A cute penguin walking in a snowy forest...",
                lines=4
            )

            negative_prompt = gr.Textbox(
                label="Negative Prompt",
                value="blurry, low quality, distorted"
            )

            steps = gr.Slider(
                minimum=10,
                maximum=40,
                value=25,
                step=1,
                label="Generation Steps"
            )

            guidance = gr.Slider(
                minimum=1,
                maximum=12,
                value=7.5,
                step=0.5,
                label="Guidance Scale"
            )

            generate_btn = gr.Button(
                "Generate Image",
                variant="primary"
            )

        with gr.Column():
            output = gr.Image(
                label="Generated Image",
                type="pil"
            )

    generate_btn.click(
        fn=generate_image,
        inputs=[
            prompt,
            negative_prompt,
            steps,
            guidance
        ],
        outputs=output
    )

    gr.Examples(
        examples=[
            ["A cute penguin walking in snow"],
            ["A futuristic city at sunset"],
            ["A beautiful flower garden, photorealistic"]
        ],
        inputs=prompt
    )

demo.queue().launch()
