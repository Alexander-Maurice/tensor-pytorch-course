# Тензор — PyTorch на практике

Русскоязычный практический курс для людей с базовым опытом Python. 45 уроков и 15 проектов: от тензоров и autograd до компьютерного зрения, последовательностей, LLM, RAG, diffusion и production-инференса.

Программа объединяет ключевые темы книг Лоуренса Морони «Искусственный интеллект и машинное обучение для программистов в PyTorch» и Эли Стивенса, Луки Антиги и Томаса Вимана «PyTorch. Освещая глубокое обучение». В интерфейсе есть карта всех 35 глав с переходами к соответствующим урокам.

## Локальный запуск

Требуется Node.js 22 или новее.

```bash
npm ci
npm run dev
```

Сборка production-версии:

```bash
npm run build
npm run preview
```

## Содержание

- **Фундамент:** окружение, тензоры, память и представление данных, autograd, первая модель.
- **Уверенное обучение:** nn.Module, Dataset/DataLoader, проектирование ML-системы, validation, классификация, регуляризация, метрики, сохранение и отладка.
- **Изображения и последовательности:** CNN, transfer learning, сегментация, подготовка текста, RNN, генерация текста, временные ряды и Transformer.
- **LLM и генеративные модели:** Hugging Face, токенизаторы, fine-tune, LoRA, Ollama, RAG, diffusion и diffusion LoRA.
- **Production:** FastAPI-инференс, `torch.export`, ONNX, ExecuTorch, Gradio и Hugging Face Spaces.
- **Дополнительные маршруты:** аудио, видео, GAN и fastai.
- **Проекты:** FashionMNIST, transfer learning, русская тональность, временные ряды, сегментация, локальный RAG, diffusion studio, production export, голосовые команды, действия в видео, DCGAN, генераторы текста CharGRU, музыки MusicGen и видео Wan2.1, классификатор питомцев на fastai.

Весь контент находится в `src/data/lessons/` и `src/data/projects/`. Карта глав книг — в `src/data/bookCoverage.ts`. Полные исходники проектов — в `examples/<slug>/`, скачиваемые ZIP — в `public/starters/`. После изменения исходников в генераторе выполни `python scripts/build_starters.py`: он заново создаст примеры, проверит синтаксис Python и соберёт архивы. Код примеров предназначен для обучения; перед самостоятельным запуском читай примечания и устанавливай согласованные версии библиотек. Материал о fastai опирается на официальный курс [fast.ai](https://course.fast.ai/) и [документацию библиотеки](https://docs.fast.ai/), но является самостоятельным адаптированным дополнением.

## Публикация на GitHub Pages

Workflow `.github/workflows/deploy.yml` собирает сайт и публикует `dist/` при push в `main`. В настройках репозитория **Settings → Pages → Source** должно быть выбрано **GitHub Actions**.

Маршрутизация использует HashRouter, поэтому прямые ссылки на уроки работают на статическом хостинге без отдельного сервера. Тема, поиск, копирование кода и фильтры работают без backend. Прогресс хранится в `localStorage` текущего браузера.

## Технологии

React, TypeScript, Vite, Tailwind CSS, Radix UI, lucide-react, react-syntax-highlighter. Шрифты Onest и JetBrains Mono поставляются локально через Fontsource.
