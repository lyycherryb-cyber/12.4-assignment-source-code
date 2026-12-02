"""任务 2：比较相同初始噪声下有提示词与空提示词的生成结果。"""

import json
from pathlib import Path

import diffusers
import torch
import transformers
from diffusers import DDIMScheduler, StableDiffusionPipeline
from PIL import Image, ImageDraw, ImageFont

# 提交自己的实验时，改成你自己写的一句提示词。
PROMPT = "A cute fluffy little brown bear with a soft sky-blue knitted scarf, color priority, sits on a stone windowsill at Shanghai Bund, watching sunset over Huangpu River, Lujiazui skyline, warm golden glow, storybook illustration, soft rim light, cozy, shallow depth of field."
MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SEED = 42
WIDTH, HEIGHT = 512, 512  # CPU 运行较慢时，可将两项一起改为 384。
STEPS = 25
GUIDANCE_SCALE = 7.5
ETA = 0.0
OUTPUT_DIR = Path(__file__).resolve().parent / "text_to_image_results2"


def save_comparison(with_prompt, empty_prompt, path):
    """按原始尺寸保存两张图的并排对照。"""
    margin = 16
    header = 40
    canvas = Image.new("RGB", (2 * WIDTH + 3 * margin, HEIGHT + header + margin), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)

    for image, label, x in (
        (with_prompt, "A. With prompt", margin),
        (empty_prompt, "B. Empty prompt", WIDTH + 2 * margin),
    ):
        canvas.paste(image.convert("RGB"), (x, header))
        draw.text((x, 10), label, fill="black", font=font)

    canvas.save(path)


def main():
    if not PROMPT.strip():
        raise ValueError("请在脚本开头的 PROMPT 中填写一句提示词。")

    # Apple Silicon 优先使用 MPS。无 MPS 时使用 CPU。
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float32
    print(f"运行设备：{device}。首次运行需要下载模型权重。", flush=True)

    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID, torch_dtype=dtype, use_safetensors=True
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)

    # 只采样一次。先在 CPU 上采样，再移动到模型所在设备。
    factor = pipe.vae_scale_factor
    if WIDTH % factor or HEIGHT % factor:
        raise ValueError(f"图像宽和高必须是 {factor} 的整数倍。")
    latent_shape = (1, pipe.unet.config.in_channels, HEIGHT // factor, WIDTH // factor)
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    initial_noise = torch.randn(latent_shape, generator=generator, dtype=dtype).to(device)
    print(f"两次生成共用的初始噪声形状：{tuple(initial_noise.shape)}", flush=True)

    settings = {
        "height": HEIGHT,
        "width": WIDTH,
        "num_inference_steps": STEPS,
        "guidance_scale": GUIDANCE_SCALE,
        "negative_prompt": "",
        "eta": ETA,  
    }

    images = []
    for label, prompt in (("图 A（有提示词）", PROMPT), ("图 B（空提示词）", "")):
        print(f"正在生成{label}……", flush=True)
        # 各传入一个副本，保证两次起点的数值一致。
        result = pipe(prompt=prompt, latents=initial_noise.clone(), **settings)
        if result.nsfw_content_detected and result.nsfw_content_detected[0]:
            raise RuntimeError(f"{label}被模型的安全检查器拦截。可更换种子后重跑两组。")
        images.append(result.images[0])

    OUTPUT_DIR.mkdir(exist_ok=True)
    images[0].save(OUTPUT_DIR / "with_prompt2.png")
    images[1].save(OUTPUT_DIR / "empty_prompt2.png")
    save_comparison(*images, OUTPUT_DIR / "comparison2.png")

    record = {
        "model_id": MODEL_ID,
        "device": str(device),
        "dtype": str(dtype),
        "seed": SEED,
        "initial_noise_shape": list(latent_shape),
        "scheduler": type(pipe.scheduler).__name__,
        "with_prompt": PROMPT,
        "empty_prompt": "",
        "torch_version": torch.__version__,
        "diffusers_version": diffusers.__version__,
        "transformers_version": transformers.__version__,
        **settings,
    }
    (OUTPUT_DIR / "settings.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"生成完成。结果保存到：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
