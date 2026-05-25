import torch
import xformers
print(f"Torch: {torch.__version__}")
print(f"xformers: {xformers.__version__}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
