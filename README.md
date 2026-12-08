# Тензор — PyTorch на практике

Русскоязычный практический курс для людей с базовым опытом Python. 16 уроков и 6 проектов: от тензоров и autograd до Hugging Face, Gradio и публикации на Spaces.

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
- **Проекты:** FashionMNIST, transfer learning, русская тональность, голосовые команды, действия в видео, DCGAN.

Весь контент находится в `src/data/lessons/` и `src/data/projects/`. Код примеров предназначен для обучения; перед самостоятельным запуском читай примечания и устанавливай согласованные версии библиотек.

## Публикация на GitHub Pages

Workflow `.github/workflows/deploy.yml` собирает сайт и публикует `dist/` при push в `main`. В настройках репозитория **Settings → Pages → Source** должно быть выбрано **GitHub Actions**.

Маршрутизация использует HashRouter, поэтому прямые ссылки на уроки работают на статическом хостинге без отдельного сервера. Тема, поиск, копирование кода и фильтры работают без backend. Прогресс хранится в `localStorage` текущего браузера.

## Технологии

React, TypeScript, Vite, Tailwind CSS, Radix UI, lucide-react, react-syntax-highlighter. Шрифты Onest и JetBrains Mono поставляются локально через Fontsource.
