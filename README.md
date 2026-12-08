# Тензор — PyTorch на практике

Русскоязычный практический курс для людей с базовым опытом Python. 21 урок и 10 проектов: от тензоров и autograd до fastai, Hugging Face, Gradio и публикации на Spaces.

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

- **Фундамент:** окружение, тензоры, autograd, первая модель.
- **Уверенное обучение:** nn.Module, Dataset/DataLoader, validation, сохранение и отладка.
- **Типы данных:** текст, аудио, видео, генеративные модели.
- **Продукт:** предобученные модели, Hugging Face, Gradio, Spaces.
- **fastai:** философия официального курса fast.ai, DataLoaders, DataBlock, Learner, fine-tune, анализ ошибок и безопасный экспорт.
- **Проекты:** FashionMNIST, transfer learning, русская тональность, голосовые команды, действия в видео, DCGAN, классификатор питомцев на fastai, генераторы текста CharGRU, музыки MusicGen и видео Wan2.1.

Весь контент находится в `src/data/lessons/` и `src/data/projects/`. Полные исходники проектов — в `examples/<slug>/`, скачиваемые ZIP — в `public/starters/`. После изменения исходников в генераторе выполни `python scripts/build_starters.py`: он заново создаст примеры, проверит синтаксис Python и соберёт архивы. Код примеров предназначен для обучения; перед самостоятельным запуском читай примечания и устанавливай согласованные версии библиотек. Материал о fastai опирается на официальный курс [fast.ai](https://course.fast.ai/) и [документацию библиотеки](https://docs.fast.ai/), но является самостоятельным адаптированным дополнением.

## Публикация на GitHub Pages

Workflow `.github/workflows/deploy.yml` собирает сайт и публикует `dist/` при push в `main`. В настройках репозитория **Settings → Pages → Source** должно быть выбрано **GitHub Actions**.

Маршрутизация использует HashRouter, поэтому прямые ссылки на уроки работают на статическом хостинге без отдельного сервера. Тема, поиск, копирование кода и фильтры работают без backend. Прогресс хранится в `localStorage` текущего браузера.

## Технологии

React, TypeScript, Vite, Tailwind CSS, Radix UI, lucide-react, react-syntax-highlighter. Шрифты Onest и JetBrains Mono поставляются локально через Fontsource.
