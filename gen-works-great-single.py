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
from transformers import AutoModel, BitsAndBytesConfig

def flush():
    gc.collect()
    torch.cuda.empty_cache()

def get_4bit_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        # CRITICAL FIX: Pascal GPUs (P100) need float32 compute to avoid NaNs/Black images
        bnb_4bit_compute_dtype=torch.float32, 
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

load_dotenv()
token = os.environ.get("HF_TOKEN")

parser = argparse.ArgumentParser(description="Z-Image-Turbo P100 Stable Version")
parser.add_argument("-p", "--prompt", type=str, required=True, help="Generation prompt")
parser.add_argument("-r", "--resolution", type=str, default="1024x768", help="Resolution WxH")
args = parser.parse_args()

try:
    width, height = map(int, args.resolution.split('x'))
except ValueError:
    print("Error: Resolution must be WxH")
    exit(1)

print(f"Loading and Quantizing (Using Float32 Compute for Pascal Stability)...")
flush()
model_id = "Tongyi-MAI/Z-Image-Turbo"

try:
    # 1. Load Transformer (4-bit weights, 32-bit math)
    transformer = ZImageTransformer2DModel.from_pretrained(
        model_id,
        subfolder="transformer",
        quantization_config=get_4bit_config(),
        device_map="auto",
        torch_dtype=torch.float32, # Changed to float32
        token=token,
        trust_remote_code=True
    )

    # 2. Load Text Encoder (4-bit weights, 32-bit math)
    text_encoder = AutoModel.from_pretrained(
        model_id,
        subfolder="text_encoder",
        quantization_config=get_4bit_config(),
        device_map="auto",
        torch_dtype=torch.float32, # Changed to float32
        token=token,
        trust_remote_code=True
    )

    # 3. Initialize Pipeline
    pipe = ZImagePipeline.from_pretrained(
        model_id,
        transformer=transformer,
        text_encoder=text_encoder,
        torch_dtype=torch.float32, # Changed to float32
        token=token
    )

    # P100 Stability & Memory Tweaks
    pipe.enable_model_cpu_offload()
    pipe.enable_attention_slicing() # Further reduces VRAM spikes
    
    # Ensure VAE is strictly float32 on CPU
    pipe.vae.to("cpu", dtype=torch.float32)

except Exception as e:
    print(f"\nCRITICAL ERROR: {e}")
    exit(1)

print(f"Generating image: '{args.prompt}'...")
flush()
start_time = time.perf_counter()

# Use standard no_grad for better compatibility with float32 on older cards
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

os.makedirs("output", exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d%H%M")
filename = f"{timestamp}-{duration_ms:06d}.png"
output_path = os.path.join("output", filename)

image.save(output_path)
flush()

print(f"\nSuccess! Saved to: {output_path}")
print(f"Generation took: {duration_ms} ms")
