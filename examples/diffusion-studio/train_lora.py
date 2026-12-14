import json
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler, StableDiffusionPipeline
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"


class CaptionImages(Dataset):
    def __init__(self, folder):
        self.folder = Path(folder)
        metadata = self.folder / "metadata.jsonl"
        if not metadata.exists():
            raise RuntimeError("Создай data/style/train/metadata.jsonl и разрешённые изображения")
        self.rows = [json.loads(line) for line in metadata.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.transform = transforms.Compose([transforms.Resize(512), transforms.CenterCrop(512), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = Image.open(self.folder / row["file_name"]).convert("RGB")
        return self.transform(image), row["text"]


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("LoRA training в этой конфигурации требует CUDA GPU")
    device = "cuda"
    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(device)
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    config = LoraConfig(r=8, lora_alpha=16, target_modules=["to_q", "to_v"], init_lora_weights="gaussian")
    unet = get_peft_model(pipe.unet, config)
    unet.print_trainable_parameters()
    unet.train()
    optimizer = torch.optim.AdamW(unet.parameters(), lr=1e-4)
    scheduler = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")
    loader = DataLoader(CaptionImages("data/style/train"), batch_size=1, shuffle=True)
    step = 0
    while step < 800:
        for images, captions in loader:
            with torch.no_grad():
                latents = pipe.vae.encode(images.to(device, dtype=torch.float16)).latent_dist.sample() * pipe.vae.config.scaling_factor
                tokens = pipe.tokenizer(list(captions), padding="max_length", max_length=pipe.tokenizer.model_max_length, truncation=True, return_tensors="pt")
                states = pipe.text_encoder(tokens.input_ids.to(device))[0]
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (latents.shape[0],), device=device).long()
            noisy = scheduler.add_noise(latents, noise, timesteps)
            predicted = unet(noisy, timesteps, states).sample
            loss = F.mse_loss(predicted.float(), noise.float())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1
            if step % 25 == 0:
                print(f"step={step} loss={loss.item():.5f}")
            if step >= 800:
                break
    Path("artifacts/style-lora").mkdir(parents=True, exist_ok=True)
    unet.save_pretrained("artifacts/style-lora")


if __name__ == "__main__":
    main()
