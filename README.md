# MLOps Project

Учебный проект по курсу MLOps.

## Цель проекта

Разработка воспроизводимого ML-пайплайна,
включающего загрузку данных из S3,
предобработку признаков, обучение модели
и предоставление предсказаний через REST API.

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

- [ ] Настройка репозитория
- [ ] Обучение модели
- [ ] Создание sklearn Pipeline
- [ ] Docker Batch
- [ ] FastAPI и Docker Compose