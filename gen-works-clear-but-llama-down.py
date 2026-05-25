import os
import time
import torch
import argparse
import gc
from datetime import datetime
from dotenv import load_dotenv

# --- Environment Setup ---
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HOME"] = "/home/nui/.cache/huggingface"

import logging
logging.getLogger("diffusers").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)

from diffusers import ZImagePipeline
from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
from transformers import BitsAndBytesConfig

def flush():
    gc.collect()
    torch.cuda.empty_cache()

# 1. Setup Arguments
load_dotenv()
token = os.environ.get("HF_TOKEN")

parser = argparse.ArgumentParser(description="Sharp 4-bit Z-Image-Turbo for P100")
parser.add_argument("-p", "--prompt", type=str, required=True)
parser.add_argument("-r", "--resolution", type=str, default="1024x1024")
args = parser.parse_args()

try:
    width, height = map(int, args.resolution.split('x'))
except ValueError:
    print("Error: Resolution must be WxH")
    exit(1)

# 2. Manual 4-bit Loading (The secret to fitting Llama + Image)
print(f"Quantizing Transformer to 4-bit (NF4)...")
model_id = "Tongyi-MAI/Z-Image-Turbo"

# NF4 is the highest quality 4-bit quantization
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float32, # Stay in float32 for Pascal stability
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

try:
    # We load the transformer first so it ACTUALLY quantizes
    transformer = ZImageTransformer2DModel.from_pretrained(
        model_id,
        subfolder="transformer",
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=torch.float32,
        token=token
    )

    # Now we pass the already-quantized transformer to the pipeline
    pipe = ZImagePipeline.from_pretrained(
        model_id,
        transformer=transformer,
        torch_dtype=torch.float32,
        token=token
    )
    
    # SHARPNESS FIXES:
    # 1. Use Model Offload (Better for P100 than Sequential)
    pipe.enable_model_cpu_offload()
    
    # 2. Force VAE to CPU in float32 for perfect, sharp assembly
    pipe.vae.to("cpu", dtype=torch.float32)
    
except Exception as e:
    print(f"\nCRITICAL ERROR: {e}")
    exit(1)

# 3. Generate Image
print(f"Generating SHARP image (4 steps): '{args.prompt}'...")
flush() 
start_time = time.perf_counter()

with torch.no_grad():
    image = pipe(
        prompt=args.prompt,
        num_inference_steps=4, 
        guidance_scale=0.0,
        width=width,
        height=height
    ).images[0]

end_time = time.perf_counter()
duration_ms = int((end_time - start_time) * 1000)

# 4. Save Logic
os.makedirs("output", exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d%H%M")
filename = f"{timestamp}-{duration_ms:06d}.png"
output_path = os.path.join("output", filename)

image.save(output_path)
flush()

print(f"\nSuccess! Saved to: {output_path}")
print(f"Generation took: {duration_ms} ms")
