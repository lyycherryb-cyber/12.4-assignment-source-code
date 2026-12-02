from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image, ImageOps

# 1. 读取脚本旁边的图片，按原比例缩放并居中裁剪
project_dir = Path(__file__).resolve().parent
image_path = project_dir / "photo.jpeg"
output_dir = project_dir / "results"

with Image.open(image_path) as image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    input_image = ImageOps.fit(
        image, (256, 256), method=Image.Resampling.LANCZOS
    )

# 2. 将像素映射到 [-1, 1]，张量排列为 [批量, 通道, 高度, 宽度]
pixels = np.array(input_image, dtype=np.float32) / 127.5 - 1.0
x = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)

# 3. 使用 CPU 加载预训练 VAE，编码后取潜变量分布的众数，再解码
device = "cpu"
vae = AutoencoderKL.from_pretrained(
    "stabilityai/sd-vae-ft-mse", use_safetensors=True
).to(device).eval()

with torch.inference_mode():
    z = vae.encode(x.to(device)).latent_dist.mode()
    reconstructed = vae.decode(z).sample

print("运行设备:", device)
print("输入张量形状:", tuple(x.shape))
print("潜变量形状:", tuple(z.shape))
print("重建张量形状:", tuple(reconstructed.shape))

# 4. 将重建张量转回 RGB 图像并保存
pixels_out = reconstructed[0].cpu().clamp(-1, 1)
pixels_out = ((pixels_out + 1) * 127.5).round().to(torch.uint8)
reconstructed_image = Image.fromarray(pixels_out.permute(1, 2, 0).numpy())

output_dir.mkdir(exist_ok=True)
input_image.save(output_dir / "input.png")
reconstructed_image.save(output_dir / "reconstruction.png")

width, height = input_image.size
comparison = Image.new("RGB", (width * 2 + 8, height), "white")
comparison.paste(input_image, (0, 0))
comparison.paste(reconstructed_image, (width + 8, 0))
comparison.save(output_dir / "vae_comparison.png")

print("结果保存位置:", output_dir)