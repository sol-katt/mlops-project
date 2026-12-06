# MLOps Project

Учебный проект по курсу MLOps.

## Цель проекта

Разработка воспроизводимого ML-пайплайна,
включающего загрузку данных из S3,
предобработку признаков, обучение модели
и предоставление предсказаний через REST API.

## ML-задача

Предсказание стоимости аренды жилья на Airbnb
на основе характеристик недвижимости.

- Тип задачи: регрессия.
- Модель: RandomForestRegressor.
- Количество объектов в исходных данных: 5724.
- Количество входных признаков: 10.
- Метрики: MAE, RMSE, R².

## Источник данных

Данные хранятся в S3-совместимом хранилище
Yandex Object Storage.

- Bucket: mlops26-course-bucket
- Key: prepared/train.csv

## Технологии

- Python
- pandas
- boto3
- scikit-learn
- FastAPI
- Docker
- Docker Compose
- Git и GitHub

## Этапы разработки

- [x] Настройка репозитория
- [x] Обучение модели
- [x] Создание sklearn Pipeline
- [x] Docker Batch
- [ ] FastAPI и Docker Compose

## Локальный запуск обучения

Создание виртуального окружения:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Скопируйте `.env.example` в `.env` и заполните
ключи доступа к S3.

Откройте `notebooks/01_training.ipynb`
и последовательно выполните все ячейки.

## Воспроизводимый ML-пайплайн

Ноутбук notebooks/02_pipeline.ipynb содержит
реализацию единого sklearn Pipeline.

Pipeline включает:

- SimpleImputer для числовых признаков;
- OneHotEncoder для категориальных признаков;
- ColumnTransformer;
- RandomForestRegressor.

После выполнения ноутбука обученный Pipeline
сохраняется в artifacts/model.pkl.

Артефакт не хранится в Git и создаётся
при выполнении обучения.

## Docker Batch

Для запуска обучения в Docker выполните:

```bash
docker compose up --build --exit-code-from train train
```

Контейнер загружает данные из S3, обучает Pipeline,
рассчитывает метрики и сохраняет model.pkl
в Docker Volume model_data.

Необходимые переменные окружения:

- AWS_ACCESS_KEY_ID
- AWS_SECRET_ACCESS_KEY
- AWS_DEFAULT_REGION
- S3_ENDPOINT_URL
- S3_BUCKET
- S3_KEY

Переменные задаются в локальном файле .env
на основе .env.example.