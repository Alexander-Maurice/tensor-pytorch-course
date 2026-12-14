import torch
from torch.utils.data import DataLoader, Dataset


class ShapeDataset(Dataset):
    def __init__(self, start_seed, length):
        self.items = [(start_seed + index) for index in range(length)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        seed = self.items[index]
        generator = torch.Generator().manual_seed(seed)
        image = torch.rand(3, 64, 64, generator=generator) * 0.15
        mask = torch.zeros(1, 64, 64)
        cx = int(torch.randint(12, 52, (), generator=generator))
        cy = int(torch.randint(12, 52, (), generator=generator))
        radius = int(torch.randint(5, 13, (), generator=generator))
        yy, xx = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
        shape = (xx - cx).square() + (yy - cy).square() <= radius**2
        mask[0, shape] = 1
        image[:, shape] = torch.rand(3, 1, generator=generator) * 0.6 + 0.4
        if seed % 2:
            image = torch.flip(image, [-1])
            mask = torch.flip(mask, [-1])
        return image, mask


def loaders():
    return (
        DataLoader(ShapeDataset(0, 800), batch_size=16, shuffle=True),
        DataLoader(ShapeDataset(1000, 200), batch_size=16),
    )
