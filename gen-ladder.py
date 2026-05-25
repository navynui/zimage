import os
import time
import torch
import argparse
import gc
import warnings
from datetime import datetime
from dotenv import load_dotenv

warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")
warnings.filterwarnings("ignore", message=".*torch_dtype.*is deprecated.*")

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
    # Reset peak stats so we see the true cost of EACH resolution
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

def get_4bit_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float32,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

load_dotenv()
token = os.environ.get("HF_TOKEN")

parser = argparse.ArgumentParser(description="Z-Image-Turbo Resolution Stress-Tester")
parser.add_argument("-p", "--prompt", type=str, required=True, help="The prompt to test")
args = parser.parse_args()

# --- THE DENSE LADDER ---
# Multiples of 16 ensure the VAE doesn't complain.
resolutions = [
    (1024, 768),   # 0.79MP
    (1280, 720),   # 0.92MP
    (1024, 1024),  # 1.05MP
    (1536, 1024),  # 1.57MP
    (1920, 1088),  # 2.09MP (Fixed 1080p)
    (2048, 864),   # 1.77MP (Cinematic)
    (2048, 1024),  # 2.10MP
    (1728, 1296),  # 2.24MP (4:3)
    (2048, 1152),  # 2.36MP (2K Widescreen)
    (2304, 1296),  # 2.98MP (3K-ish)
    (2560, 1440),  # 3.68MP (1440p - P100 will likely OOM here)
]

print(f"Initializing Pipeline (Using Float32 Compute for Pascal)...")
flush()
model_id = "Tongyi-MAI/Z-Image-Turbo"

try:
    transformer = ZImageTransformer2DModel.from_pretrained(
        model_id, subfolder="transformer",
        quantization_config=get_4bit_config(),
        device_map="auto", torch_dtype=torch.float32,
        token=token, trust_remote_code=True
    )
    text_encoder = AutoModel.from_pretrained(
        model_id, subfolder="text_encoder",
        quantization_config=get_4bit_config(),
        device_map="auto", torch_dtype=torch.float32,
        token=token, trust_remote_code=True
    )
    pipe = ZImagePipeline.from_pretrained(
        model_id, transformer=transformer, text_encoder=text_encoder,
        torch_dtype=torch.float32, token=token
    )
    pipe.enable_model_cpu_offload()
    pipe.enable_attention_slicing()
    pipe.vae.to("cpu", dtype=torch.float32)

except Exception as e:
    print(f"\nCRITICAL ERROR during loading: {e}")
    exit(1)

print(f"\nStarting Stress Test for prompt: '{args.prompt[:50]}...'")
os.makedirs("output/stress_test", exist_ok=True)

for w, h in resolutions:
    # Ensure dimensions are multiples of 8 (some models are pickier than others)
    w = (w // 8) * 8
    h = (h // 8) * 8
    
    print(f"\n>>> TESTING RESOLUTION: {w}x{h} ({ (w*h)/1e6 :.2f} MP)")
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
        
        # This will now show the VRAM cost for JUST this resolution
        vram_peak = torch.cuda.max_memory_allocated() / 1024**2
        
        filename = f"stress_{w}x{h}_{duration_ms}ms.png"
        output_path = os.path.join("output/stress_test", filename)
        image.save(output_path)
        
        print(f"    SUCCESS: Saved to {output_path}")
        print(f"    TIME: {duration_ms}ms | Resolution VRAM Peak: {vram_peak:.2f}MB")
        
    except torch.cuda.OutOfMemoryError:
        print(f"    !!! OOM DETECTED at {w}x{h} !!!")
        print("    Limit reached. Stopping stress test.")
        break
    except Exception as e:
        print(f"    FAILED at {w}x{h}: {e}")
        # Don't break on simple math errors, just skip
        continue

print(f"\nStress test complete. Results in 'output/stress_test/'.")
