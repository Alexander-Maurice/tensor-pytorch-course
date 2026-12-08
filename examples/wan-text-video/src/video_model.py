import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline

if not torch.cuda.is_available():
    raise RuntimeError("Для этого проекта нужна NVIDIA CUDA GPU")

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
vae = AutoencoderKLWan.from_pretrained(MODEL_ID, subfolder="vae", dtype=torch.float32)
pipe = WanPipeline.from_pretrained(MODEL_ID, vae=vae, dtype=torch.bfloat16)
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)
# По очереди переносит активные компоненты на GPU, снижая постоянный расход VRAM.
pipe.enable_model_cpu_offload()
pipe.set_progress_bar_config(disable=False)
