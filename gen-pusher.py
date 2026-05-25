import os
import time
import torch
import argparse
import gc
import warnings
from datetime import datetime
from dotenv import load_dotenv

# --- Warning Suppression ---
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
parser = argparse.ArgumentParser(description="Z-Image-Turbo Resolution Stress-Tester")
parser.add_argument("-p", "--prompt", type=str, required=True, help="The prompt to test")
args = parser.parse_args()

# 2. Define the Resolution Ladder (Width, Height)
# We start from your stable 1024x768 and push toward the 2K barrier
resolutions = [
    (1024, 768),   # Base
    (1280, 720),   # 720p
    (1024, 1024),  # 1MP Square
    (1536, 1024),  # 1.5MP (Previous Success)
    (1920, 1080),  # 2MP (Full HD)
    (2048, 864),   # Cinematic Ultrawide (Previous Success)
    (2048, 1024),  # 2:1 Large
    (2048, 1152),  # 2K Widescreen - Likely the Breaking Point
]

# 3. Initialize Pipeline (ONCE)
print(f"Initializing Pipeline (Using Float32 Compute for Pascal)...")
flush()
model_id = "Tongyi-MAI/Z-Image-Turbo"

try:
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

# 4. Stress Test Loop
print(f"\nStarting Stress Test for prompt: '{args.prompt[:50]}...'")
os.makedirs("output/stress_test", exist_ok=True)

for w, h in resolutions:
    print(f"\n>>> TESTING RESOLUTION: {w}x{h} ({ (w*h)/1e6 :.2f} Megapixels)")
    flush()
    
    start_time = time.perf_counter()
    
    try:
        with torch.no_grad():
            image = pipe(
                prompt=args.prompt,
                num_inference_steps=4,
                guidance_scale=0.0,
                width=w,
                height=h
            ).images[0]
            
        end_time = time.perf_counter()
        duration_ms = int((end_time - start_time) * 1000)
        
        # Check current VRAM usage via torch for the logs
        vram_used = torch.cuda.max_memory_allocated() / 1024**2
        
        filename = f"stress_{w}x{h}_{duration_ms}ms.png"
        output_path = os.path.join("output/stress_test", filename)
        image.save(output_path)
        
        print(f"    SUCCESS: Saved to {output_path}")
        print(f"    TIME: {duration_ms}ms | Peak VRAM (Approx): {vram_used:.2f}MB")
        
    except torch.cuda.OutOfMemoryError:
        print(f"    !!! OOM DETECTED at {w}x{h} !!!")
        print("    Tesla P100 memory limit reached. Stopping stress test.")
        break
    except Exception as e:
        print(f"    FAILED at {w}x{h}: {e}")
        break

print(f"\nStress test complete. Results in 'output/stress_test/'.")
