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
- [x] FastAPI и Docker Compose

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


## Запуск полного проекта

Для сборки и запуска контейнеров:

```bash
docker compose up --build
```

Сервис train загружает данные из S3, обучает
Pipeline и сохраняет его в Docker Volume.

После успешного завершения train запускается
сервис api, который загружает готовый Pipeline.

Swagger UI: http://localhost:8000/docs

Проверка работоспособности:

```bash
curl http://localhost:8000/health
```

## Пример запроса

POST /predict

```json
{
    "latitude": 51.43411,
    "longitude": -0.16102,
    "accommodates": 2,
    "bathrooms": 1.0,
    "bedrooms": 1.0,
    "beds": 1.0,
    "minimum_nights": 1.0,
    "neighbourhood_cleansed": "Wandsworth",
    "property_type": "Entire serviced apartment",
    "room_type": "Entire home/apt"
}
```

Пример ответа:

```json
{"prediction": 146.67}
```

Остановка контейнеров:

```bash
docker compose down
```

## Структура проекта

- notebooks/ — ноутбуки обучения и Pipeline.
- src/data.py — загрузка данных из S3.
- src/pipeline.py — создание sklearn Pipeline.
- src/train.py — обучение и сохранение модели.
- src/api.py — FastAPI-приложение.
- Dockerfile.train — образ обучения.
- Dockerfile.api — образ API.
- compose.yaml — конфигурация Docker Compose.
- requirements.txt — зависимости ноутбуков.
- requirements-docker.txt — зависимости обучения.
- requirements-api.txt — зависимости API.
- .env.example — шаблон переменных окружения.


# ДЗ2. MLflow, тестирование, CI и Streamlit

## Этапы разработки

- [x] MLflow
- [ ] Pytest
- [ ] GitHub Actions
- [ ] Streamlit
- [ ] Дополнительное задание: статистическое сравнение моделей

## Настройка окружения для ДЗ2

Используется Python 3.12.

```bash
python3.12 -m venv .venv-dz2
source .venv-dz2/bin/activate
pip install -r requirements-dz2.txt
```

## MLflow

Ноутбук `notebooks/03_mlflow.ipynb` содержит
сравнение двух конфигураций RandomForestRegressor.

Для каждого эксперимента регистрируются:
- гиперпараметры модели;
- метрики MAE, RMSE и R²;
- обученный sklearn Pipeline.

Результаты экспериментов хранятся локально
в директории `mlruns/`.

Для запуска необходимо настроить доступ к S3
через файл `.env` и выполнить все ячейки ноутбука.

### Результаты экспериментов

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest Baseline | 104.3278 | 663.0519 | 0.1853 |
| Random Forest Regularized | 103.9703 | 667.2585 | 0.1749 |

Оба эксперимента успешно зарегистрированы в MLflow.
Проверена возможность загрузки сохранённого Pipeline.