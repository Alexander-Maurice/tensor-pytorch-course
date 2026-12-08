import { ClipboardCheck, Code2, Database, Rocket, Save, ScanSearch } from 'lucide-react'
import { CodeBlock } from '@/components/CodeBlock'
import { usePageTitle } from '@/hooks/usePageTitle'

const groups = [
  {
    id: 'tensors', icon: Code2, title: 'Тензоры и устройство', description: 'Создание, форма, тип и перенос.',
    code: `import torch

x = torch.tensor([[1., 2.], [3., 4.]])
print(x.shape, x.dtype)

x = x.reshape(-1)       # вытянуть в вектор
x = x.unsqueeze(0)      # добавить размер
x = x.float()           # привести к float32

device = "cuda" if torch.cuda.is_available() else "cpu"
x = x.to(device)`,
  },
  {
    id: 'data', icon: Database, title: 'Данные и батчи', description: 'Стандартная загрузка и DataLoader.',
    code: `from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.ToTensor()
train_set = datasets.FashionMNIST(
    "data", train=True, download=True, transform=transform
)
train_loader = DataLoader(
    train_set, batch_size=64, shuffle=True
)

images, labels = next(iter(train_loader))
print(images.shape, labels.shape)`,
  },
  {
    id: 'model', icon: ClipboardCheck, title: 'Модель', description: 'Архитектура, логиты и оптимизатор.',
    code: `from torch import nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)

model = Model().to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)`,
  },
  {
    id: 'train', icon: Rocket, title: 'Цикл обучения', description: 'Пять движений в правильном порядке.',
    code: `model.train()
for images, labels in train_loader:
    images = images.to(device)
    labels = labels.to(device)

    optimizer.zero_grad()
    logits = model(images)
    loss = loss_fn(logits, labels)
    loss.backward()
    optimizer.step()`,
  },
  {
    id: 'eval', icon: ScanSearch, title: 'Проверка', description: 'Eval-режим, отсутствие градиентов и accuracy.',
    code: `model.eval()
correct = 0
total = 0

with torch.inference_mode():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)

print("Accuracy:", correct / total)`,
  },
  {
    id: 'save', icon: Save, title: 'Сохранение', description: 'Веса, классы и безопасная загрузка.',
    code: `torch.save({
    "model": model.state_dict(),
    "classes": classes,
}, "model.pt")

checkpoint = torch.load(
    "model.pt", map_location="cpu", weights_only=True
)
model.load_state_dict(checkpoint["model"])
model.eval()
classes = checkpoint["classes"]`,
  },
  {
    id: 'hub', icon: Code2, title: 'Hugging Face', description: 'Pipeline и загрузка собственной модели.',
    code: `from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="ЛОГИН/ИМЯ-МОДЕЛИ",
)
print(classifier("Пример текста", top_k=None))

# Авторизация в терминале:
# hf auth login`,
  },
  {
    id: 'gradio', icon: Rocket, title: 'Gradio и деплой', description: 'Функция, интерфейс и постоянный Space.',
    code: `import gradio as gr

def predict(text):
    if not text.strip():
        return {}
    return classifier(text)[0]

demo = gr.Interface(
    predict,
    gr.Textbox(label="Текст"),
    gr.Label(label="Результат"),
)
demo.launch()

# Постоянный хостинг: создай Gradio Space
# и отправь app.py, requirements.txt, README.md`,
  },
]

export default function Cheatsheet() {
  usePageTitle('Шпаргалка PyTorch')
  return (
    <div className="page-shell py-12 sm:py-16">
      <header className="max-w-3xl"><p className="text-sm font-semibold text-primary">Всё под рукой</p><h1 className="mt-4 text-4xl font-extrabold tracking-[-0.04em] sm:text-5xl">Шпаргалка PyTorch</h1><p className="mt-5 text-lg leading-8 text-muted-foreground">Минимальные шаблоны для ежедневной работы. Копируй, меняй данные и архитектуру, но сохраняй порядок операций.</p></header>
      <nav className="mt-10 flex flex-wrap gap-2 border-y border-border py-5" aria-label="Разделы шпаргалки">{groups.map(group => <a key={group.id} href={`#${group.id}`} className="rounded-full bg-surface px-3 py-2 text-xs font-medium text-muted-foreground transition hover:bg-surface-hover hover:text-foreground focus-visible:outline-2 focus-visible:outline-primary">{group.title}</a>)}</nav>
      <div className="mt-10 grid items-start gap-6 lg:grid-cols-2">{groups.map(group => <section key={group.id} id={group.id} className="min-w-0 rounded-2xl border border-border bg-card p-5 sm:p-6"><div className="flex items-start gap-3"><group.icon className="mt-1 size-5 shrink-0 text-primary" /><div><h2 className="text-xl font-bold">{group.title}</h2><p className="mt-1 text-sm text-muted-foreground">{group.description}</p></div></div><CodeBlock block={{ title: `${group.id}.py`, language: 'python', code: group.code }} /></section>)}</div>
    </div>
  )
}
