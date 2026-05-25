import os
import sys
import torch
import torch.utils._pytree

# --- Environment Setup (MUST BE BEFORE IMPORTS) ---
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HOME"] = "/home/nui/.cache/huggingface"
# --------------------------------------------------

# --- P100 Compatibility Bridge ---
for i in range(1, 8):
    if not hasattr(torch, f"int{i}"):
        setattr(torch, f"int{i}", torch.int8)
if not hasattr(torch.utils._pytree, "register_constant"):
    torch.utils._pytree.register_constant = lambda x: x
# ---------------------------------

import time
import json
import gc
import warnings
from datetime import datetime
from dotenv import load_dotenv

# Suppress warnings
warnings.filterwarnings("ignore")
import logging
logging.getLogger("diffusers").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)

from diffusers import ZImagePipeline
from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
from transformers import AutoModel, BitsAndBytesConfig

load_dotenv()

def log_json(data):
    data["timestamp"] = datetime.now().isoformat()
    print(json.dumps(data), flush=True)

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

def main():
    # Initialize JSON logging immediately
    log_json({"status": "loading", "message": "Bridge Script Started."})

    import argparse
    parser = argparse.ArgumentParser(description="Z-Image-Turbo One-Shot Generator")
    parser.add_argument("-p", "--prompt", type=str, help="Single generation prompt")
    parser.add_argument("-r", "--resolution", type=str, default="1920x1088", help="Resolution WxH")
    parser.add_argument("-b", "--batch", action="store_true", help="Run in batch mode using PROMPTS file")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    model_id = "Tongyi-MAI/Z-Image-Turbo"

    try:
        flush()
        log_json({"status": "loading", "message": "Loading Transformer (NF4)..."})
        transformer = ZImageTransformer2DModel.from_pretrained(
            model_id,
            subfolder="transformer",
            quantization_config=get_4bit_config(),
            device_map="auto",
            torch_dtype=torch.float32, 
            token=token,
            trust_remote_code=True
        )

        log_json({"status": "loading", "message": "Loading Text Encoder (NF4)..."})
        text_encoder = AutoModel.from_pretrained(
            model_id,
            subfolder="text_encoder",
            quantization_config=get_4bit_config(),
            device_map="auto",
            torch_dtype=torch.float32, 
            token=token,
            trust_remote_code=True
        )

        log_json({"status": "loading", "message": "Assembling Pipeline..."})
        pipe = ZImagePipeline.from_pretrained(
            model_id,
            transformer=transformer,
            text_encoder=text_encoder,
            torch_dtype=torch.float32,
            token=token
        )

        log_json({"status": "loading", "message": "Applying Optimizations..."})
        pipe.enable_model_cpu_offload()
        pipe.enable_attention_slicing()
        pipe.vae.to("cpu", dtype=torch.float32)
        
        log_json({"status": "ready", "message": "Pipeline ready."})

        def generate(prompt, resolution):
            try:
                width, height = map(int, resolution.split('x'))
            except:
                width, height = 1920, 1088
                
            flush()
            start_time = time.perf_counter()
            log_json({"status": "generating", "message": f"Generating: {prompt[:50]}..."})
            
            with torch.no_grad():
                image = pipe(
                    prompt=prompt,
                    num_inference_steps=4,
                    guidance_scale=0.0,
                    width=width,
                    height=height
                ).images[0]

            end_time = time.perf_counter()
            duration_ms = int((end_time - start_time) * 1000)
            
            timestamp = datetime.now().strftime("%Y%m%d%H%M")
            os.makedirs("output", exist_ok=True)
            filename = f"{timestamp}_{duration_ms:06d}.png"
            output_path = os.path.join("output", filename)
            image.save(output_path)
            
            return {"status": "success", "image": filename, "duration_ms": duration_ms, "prompt": prompt}

        # Execution Logic
        if args.batch:
            prompts_file = "PROMPTS"
            if os.path.exists(prompts_file):
                with open(prompts_file, "r") as f:
                    prompts = [line.strip() for line in f if line.strip() and not line.startswith("#")]
                
                log_json({"status": "info", "message": f"Found {len(prompts)} prompts in batch."})
                for i, p in enumerate(prompts):
                    log_json({"status": "info", "message": f"Batch Progress: {i+1}/{len(prompts)}"})
                    result = generate(p, args.resolution)
                    log_json(result)
            else:
                log_json({"status": "error", "message": "PROMPTS file not found."})
        elif args.prompt:
            result = generate(args.prompt, args.resolution)
            log_json(result)
        else:
            log_json({"status": "error", "message": "No prompt specified."})

    except Exception as e:
        import traceback
        log_json({"status": "error", "message": f"Process failed: {str(e)}", "traceback": traceback.format_exc()})
        sys.exit(1)

    log_json({"status": "shutdown", "message": "Generation complete. Unloading pipeline."})

if __name__ == "__main__":
    main()
