import os
import time
import torch
import torch.utils._pytree  # Ensure this is imported first

# --- P100 Compatibility Bridge ---
# 1. Mock missing integer types
for i in range(1, 8):
    if not hasattr(torch, f"int{i}"):
        setattr(torch, f"int{i}", torch.int8)

# 2. Mock missing register_constant utility
if not hasattr(torch.utils._pytree, "register_constant"):
    torch.utils._pytree.register_constant = lambda x: x
# ---------------------------------

import argparse
import gc
import warnings
from datetime import datetime
from dotenv import load_dotenv

# --- Warning Suppression ---
# This hides the specific "torch_dtype is deprecated" and "symlink" noise
warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")
warnings.filterwarnings("ignore", message=".*torch_dtype.*is deprecated.*")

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
        bnb_4bit_compute_dtype=torch.float32, 
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

load_dotenv()
token = os.environ.get("HF_TOKEN")

# 1. Setup Arguments
parser = argparse.ArgumentParser(description="Z-Image-Turbo Batch Optimized for Tesla P100")
parser.add_argument("-p", "--prompt", type=str, help="Single generation prompt (optional)")
parser.add_argument("-r", "--resolution", type=str, default="1920x1088", help="Resolution WxH")
args = parser.parse_args()

# 2. Determine Prompt Source
prompts = []
if args.prompt:
    prompts = [args.prompt]
else:
    prompt_file = "PROMPTS"
    if os.path.exists(prompt_file):
        with open(prompt_file, "r") as f:
            prompts = [line.strip() for line in f if line.strip() and not line.startswith("#")]
        print(f"Loaded {len(prompts)} prompts from {prompt_file}.")
    else:
        print(f"Error: No prompt provided and '{prompt_file}' file not found.")
        exit(1)

try:
    width, height = map(int, args.resolution.split('x'))
except ValueError:
    print("Error: Resolution must be WxH")
    exit(1)

# 3. Initialize Pipeline
print(f"Initializing Pipeline (Using Float32 Compute for Pascal)...")
flush()
model_id = "Tongyi-MAI/Z-Image-Turbo"

try:
    # REVERTED TO torch_dtype: diffusers components require this specific key
    transformer = ZImageTransformer2DModel.from_pretrained(
        model_id,
        subfolder="transformer",
        quantization_config=get_4bit_config(),
        device_map="auto",
        torch_dtype=torch.float32, 
        token=token,
        trust_remote_code=True
    )

    text_encoder = AutoModel.from_pretrained(
        model_id,
        subfolder="text_encoder",
        quantization_config=get_4bit_config(),
        device_map="auto",
        torch_dtype=torch.float32, 
        token=token,
        trust_remote_code=True
    )

    pipe = ZImagePipeline.from_pretrained(
        model_id,
        transformer=transformer,
        text_encoder=text_encoder,
        torch_dtype=torch.float32,
        token=token
    )

    pipe.enable_model_cpu_offload()
    pipe.enable_attention_slicing()
    pipe.vae.to("cpu", dtype=torch.float32)

except Exception as e:
    print(f"\nCRITICAL ERROR during loading: {e}")
    exit(1)

# 4. Batch Generation Loop
print(f"Starting batch generation of {len(prompts)} images...\n")
os.makedirs("output", exist_ok=True)

for i, current_prompt in enumerate(prompts):
    print(f"[{i+1}/{len(prompts)}] Generating: '{current_prompt[:50]}...'")
    flush()
    
    start_time = time.perf_counter()
    
    with torch.no_grad():
        image = pipe(
            prompt=current_prompt,
            num_inference_steps=4,
            guidance_scale=0.0,
            width=width,
            height=height
        ).images[0]

    end_time = time.perf_counter()
    duration_ms = int((end_time - start_time) * 1000)

    timestamp = datetime.now().strftime("%Y%m%d%H%M")
    filename = f"{timestamp}_{i:03d}-{duration_ms:06d}.png"
    output_path = os.path.join("output", filename)

    image.save(output_path)
    print(f"      Done in {duration_ms}ms -> {output_path}")

print(f"\nBatch complete! All images saved to 'output/' folder.")
