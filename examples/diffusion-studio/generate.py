import argparse
import json
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", default="artifacts/image.png")
    parser.add_argument("--lora")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Для этой конфигурации нужна CUDA GPU")
    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to("cuda")
    if args.lora:
        pipe.load_lora_weights(args.lora)
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    image = pipe(args.prompt, num_inference_steps=args.steps, guidance_scale=7.5, generator=generator).images[0]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    output.with_suffix(".json").write_text(json.dumps({"model": MODEL_ID, "prompt": args.prompt, "lora": args.lora, "seed": args.seed, "steps": args.steps, "guidance_scale": 7.5}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
