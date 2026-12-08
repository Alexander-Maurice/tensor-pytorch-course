from pathlib import Path

import torch
from torch import nn
from torchvision import datasets, transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader

from src.models import build_discriminator, build_generator

LATENT = 100


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    dataset = datasets.MNIST("data", train=True, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=128, shuffle=True)
    generator = build_generator(LATENT).to(device)
    discriminator = build_discriminator().to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    fixed_noise = torch.randn(64, LATENT, device=device)
    Path("artifacts").mkdir(exist_ok=True)

    for epoch in range(3):
        for real, _ in loader:
            real = real.to(device)
            batch_size = len(real)
            opt_d.zero_grad()
            real_loss = loss_fn(discriminator(real), torch.ones(batch_size, 1, device=device))
            fake = generator(torch.randn(batch_size, LATENT, device=device))
            fake_loss = loss_fn(discriminator(fake.detach()), torch.zeros(batch_size, 1, device=device))
            (real_loss + fake_loss).backward()
            opt_d.step()

            opt_g.zero_grad()
            g_loss = loss_fn(discriminator(fake), torch.ones(batch_size, 1, device=device))
            g_loss.backward()
            opt_g.step()

        generator.eval()
        with torch.inference_mode():
            samples = generator(fixed_noise).cpu()
        save_image(samples, f"artifacts/epoch-{epoch + 1}.png", nrow=8, normalize=True, value_range=(-1, 1))
        torch.save({"generator": generator.state_dict(), "latent": LATENT}, "artifacts/generator.pt")
        generator.train()
        print(f"epoch={epoch + 1}: D={real_loss.item() + fake_loss.item():.4f}, G={g_loss.item():.4f}")


if __name__ == "__main__":
    main()
