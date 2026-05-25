import os
import sys
import torch
print("DEBUG: Starting minimal test...")
import torch.utils._pytree
for i in range(1, 8):
    if not hasattr(torch, f"int{i}"):
        setattr(torch, f"int{i}", torch.int8)
if not hasattr(torch.utils._pytree, "register_constant"):
    torch.utils._pytree.register_constant = lambda x: x

print("DEBUG: Imports starting...")
from diffusers import ZImagePipeline
from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
from transformers import AutoModel, BitsAndBytesConfig
import gc
from dotenv import load_dotenv

print("DEBUG: Loading dotenv...")
load_dotenv()
os.environ["HF_HOME"] = "/home/nui/.cache/huggingface"
os.environ["HF_HUB_OFFLINE"] = "1"
token = os.environ.get("HF_TOKEN")
print(f"DEBUG: Token found: {bool(token)}")

model_id = "Tongyi-MAI/Z-Image-Turbo"

def get_4bit_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float32,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

print("DEBUG: Loading Transformer...")
try:
    transformer = ZImageTransformer2DModel.from_pretrained(
        model_id,
        subfolder="transformer",
        quantization_config=get_4bit_config(),
        device_map="cuda:0",
        torch_dtype=torch.float32, 
        token=token,
        trust_remote_code=True
    )
    print("DEBUG: Transformer Loaded!")
except Exception as e:
    print(f"DEBUG: ERROR: {str(e)}")
    import traceback
    traceback.print_exc()
