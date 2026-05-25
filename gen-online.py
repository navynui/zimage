import os
import time
from datetime import datetime
import argparse
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

# 1. Setup and Arguments
load_dotenv()

parser = argparse.ArgumentParser(description="Generate images via Z-Image-Turbo")
parser.add_argument("-p", "--prompt", type=str, required=True, help="The prompt for image generation")
parser.add_argument("-r", "--resolution", type=str, default="1024x768", help="Resolution format WxH (e.g., 1024x768)")
args = parser.parse_args()

# Parse resolution
try:
    width, height = map(int, args.resolution.split('x'))
except ValueError:
    print("Error: Resolution must be in 'WidthxHeight' format (e.g., 1024x768)")
    exit(1)

client = InferenceClient(
    provider="fal-ai",
    api_key=os.environ.get("HF_TOKEN"),
)

# 2. Generate the image
print(f"Generating image: '{args.prompt}' at {args.resolution}...")

start_time = time.perf_counter()

image = client.text_to_image(
    args.prompt,
    model="Tongyi-MAI/Z-Image-Turbo",
    width=width,
    height=height
)

end_time = time.perf_counter()
duration_ms = int((end_time - start_time) * 1000)

# 3. Save the image with specific formatting
os.makedirs("output", exist_ok=True)

# Format: YYYYMMDDHHMM-ms.png (ms padded to 6 digits for sorting)
timestamp = datetime.now().strftime("%Y%m%d%H%M")
filename = f"{timestamp}-{duration_ms:06d}.png"
output_path = os.path.join("output", filename)

image.save(output_path)

print(f"Image saved as '{output_path}'!")
print(f"Generation took {duration_ms} ms.")
