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
- [ ] Создание sklearn Pipeline
- [ ] Docker Batch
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