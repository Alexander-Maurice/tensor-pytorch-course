export type BookChapter = {
  number: number
  title: string
  topics: string[]
  lessonSlugs: string[]
}

export type BookSource = {
  id: 'moroney' | 'stevens'
  author: string
  title: string
  role: string
  chapters: BookChapter[]
}

export const bookSources: BookSource[] = [
  {
    id: 'moroney', author: 'Лоуренс Морони',
    title: 'Искусственный интеллект и машинное обучение для программистов в PyTorch',
    role: 'Практический маршрут: от первой модели до LLM, RAG, diffusion и развёртывания.',
    chapters: [
      { number: 1, title: 'Знакомство с PyTorch', topics: ['ML вместо ручных правил', 'первая линейная модель', 'среда PyTorch'], lessonSlugs: ['start', 'first-training'] },
      { number: 2, title: 'Введение в компьютерное зрение', topics: ['FashionMNIST', 'классификация', 'переобучение и ранняя остановка'], lessonSlugs: ['classification', 'regularization'] },
      { number: 3, title: 'Обнаружение признаков на изображениях', topics: ['свёртки и pooling', 'аугментация', 'transfer learning', 'dropout'], lessonSlugs: ['cnn-basics', 'transfer-learning', 'regularization'] },
      { number: 4, title: 'PyTorch в данные', topics: ['Dataset и DataLoader', 'ETL', 'batching и shuffling', 'samplers и workers'], lessonSlugs: ['datasets', 'project-design'] },
      { number: 5, title: 'Введение в обработку естественного языка', topics: ['очистка текста', 'CSV и JSON', 'OOV', 'padding'], lessonSlugs: ['text-preparation'] },
      { number: 6, title: 'Смысл предложения через эмбеддинги', topics: ['embeddings', 'визуализация векторов', 'предобученные embeddings', 'регуляризация'], lessonSlugs: ['text', 'regularization'] },
      { number: 7, title: 'Рекуррентные сети для естественного языка', topics: ['порядок слов', 'RNN', 'LSTM', 'pretrained embeddings'], lessonSlugs: ['rnn'] },
      { number: 8, title: 'Создание текста с помощью ML', topics: ['окна и seed', 'next-word generation', 'character generation', 'learning rate'], lessonSlugs: ['text-generation'] },
      { number: 9, title: 'Последовательности и временные ряды', topics: ['тренд и сезонность', 'автокорреляция', 'naive forecast', 'MAE и MSE'], lessonSlugs: ['time-series'] },
      { number: 10, title: 'ML-модели для предсказания последовательностей', topics: ['windowed dataset', 'DNN', 'scheduler', 'оценка прогноза'], lessonSlugs: ['time-series', 'sequence-models'] },
      { number: 11, title: 'Свёрточные и рекуррентные методы для последовательностей', topics: ['Conv1D', 'RNN/GRU/LSTM', 'bidirectional', 'погодные данные'], lessonSlugs: ['sequence-models'] },
      { number: 12, title: 'Концепция инференса', topics: ['pre-processing', 'post-processing', 'Softmax и TopK', 'контракт входа'], lessonSlugs: ['inference-serving'] },
      { number: 13, title: 'Хостинг и обслуживание моделей PyTorch', topics: ['handlers и workers', 'model archive', 'Flask', 'метрики сервиса'], lessonSlugs: ['inference-serving', 'deployment'] },
      { number: 14, title: 'Использование сторонних моделей из хабов', topics: ['Hugging Face Hub', 'PyTorch Hub', 'torchvision', 'NLP-модели'], lessonSlugs: ['pretrained', 'huggingface'] },
      { number: 15, title: 'Трансформеры', topics: ['self-attention', 'encoder/decoder', 'positional encoding', 'WordPiece/BPE/SentencePiece'], lessonSlugs: ['transformers', 'tokenizers'] },
      { number: 16, title: 'LLM с пользовательскими данными', topics: ['fine-tuning LLM', 'Trainer', 'prompt tuning', 'оценка'], lessonSlugs: ['llm-finetune', 'parameter-efficient'] },
      { number: 17, title: 'Обслуживание LLM с помощью Ollama', topics: ['локальный сервер', 'HTTP API', 'веб-приложение', 'multimodal LLM'], lessonSlugs: ['local-llm'] },
      { number: 18, title: 'Знакомство с RAG', topics: ['chunking', 'embeddings и similarity', 'ChromaDB', 'hosted и local LLM'], lessonSlugs: ['rag'] },
      { number: 19, title: 'Генеративные модели с Hugging Face Diffusers', topics: ['diffusion', 'text-to-image', 'img2img', 'inpainting'], lessonSlugs: ['diffusion'] },
      { number: 20, title: 'Настройка генеративных моделей изображений с LoRA', topics: ['датасет', 'LoRA training', 'публикация адаптера', 'кастомная генерация'], lessonSlugs: ['diffusion-lora'] },
    ],
  },
  {
    id: 'stevens', author: 'Эли Стивенс, Лука Антига, Томас Виман',
    title: 'PyTorch. Освещая глубокое обучение',
    role: 'Глубина и инженерная дисциплина: память тензоров, обучение, метрики и сквозной проект.',
    chapters: [
      { number: 1, title: 'Знакомство с глубоким обучением и PyTorch', topics: ['eager execution', 'экосистема', 'аппаратные требования'], lessonSlugs: ['start'] },
      { number: 2, title: 'Предобученные сети', topics: ['AlexNet и ResNet', 'GAN и CycleGAN', 'image captioning', 'Torch Hub'], lessonSlugs: ['pretrained', 'generative', 'huggingface'] },
      { number: 3, title: 'В начале был тензор…', topics: ['dtype и named tensors', 'storage/views/stride', 'contiguous', 'NumPy/GPU/serialization'], lessonSlugs: ['tensors', 'tensor-memory'] },
      { number: 4, title: 'Представление реальных данных тензорами', topics: ['изображения и 3D volumes', 'таблицы и one-hot', 'временные ряды', 'текст'], lessonSlugs: ['data-representations', 'text-preparation'] },
      { number: 5, title: 'Внутренняя кухня обучения', topics: ['loss и gradient descent', 'autograd', 'optimizers', 'train/validation'], lessonSlugs: ['autograd', 'first-training', 'validation'] },
      { number: 6, title: 'Аппроксимация данных нейронной сетью', topics: ['activations', 'nn.Module', 'Sequential', 'forward и __call__'], lessonSlugs: ['nn-module'] },
      { number: 7, title: 'Различаем птиц и самолёты', topics: ['CIFAR', 'logits/Softmax/cross-entropy', 'fully connected limits'], lessonSlugs: ['classification'] },
      { number: 8, title: 'Обобщение с помощью свёрток', topics: ['locality и receptive field', 'padding/pooling', 'regularization', 'сохранение и GPU'], lessonSlugs: ['cnn-basics', 'regularization', 'save-debug'] },
      { number: 9, title: 'Применение PyTorch в большом проекте', topics: ['декомпозиция', 'границы этапов', 'ответственность и ограничения'], lessonSlugs: ['project-design'] },
      { number: 10, title: 'Объединение источников данных', topics: ['CT и voxel coordinates', 'кэширование', 'визуализация', 'отсутствие утечек'], lessonSlugs: ['project-design', 'data-representations'] },
      { number: 11, title: 'Обучение классификации кандидатов', topics: ['training loop', 'DataLoader workers', 'логирование', 'TensorBoard'], lessonSlugs: ['save-debug', 'datasets'] },
      { number: 12, title: 'Метрики и дополнения для улучшения обучения', topics: ['TP/TN/FP/FN', 'precision/recall/F1', 'балансировка', 'augmentation'], lessonSlugs: ['metrics', 'regularization'] },
      { number: 13, title: 'Поиск объектов с помощью сегментации', topics: ['U-Net', 'semantic segmentation', 'Dice', '2D/3D crops и weighted loss'], lessonSlugs: ['segmentation'] },
      { number: 14, title: 'Сквозной анализ и развитие проекта', topics: ['grouping и classification', 'patient-level split', 'AUC', 'end-to-end evaluation'], lessonSlugs: ['vision-pipeline', 'metrics'] },
      { number: 15, title: 'Развёртывание в производстве', topics: ['Flask и batching', 'ONNX', 'TorchScript как legacy', 'C++/mobile и quantization'], lessonSlugs: ['inference-serving', 'export-production'] },
    ],
  },
]

export const modernUpdates = [
  { old: 'TorchServe как новый сервер', now: 'Архитектуру разбираем для чтения книги; новый практический сервис строим на FastAPI, потому что TorchServe больше активно не поддерживается.' },
  { old: 'TorchScript для нового экспорта', now: 'trace/script объясняем как legacy; практика использует torch.export, ONNX и ExecuTorch.' },
  { old: 'Медицинский CT как готовый диагноз', now: 'Изучаем только инженерию данных и сквозного конвейера; диагностические выводы не делаем.' },
]
