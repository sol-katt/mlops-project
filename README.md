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
- MLflow
- Pytest
- GitHub Actions
- Streamlit

## Этапы разработки

### ДЗ1. ML-пайплайн и Docker

- [x] Настройка репозитория
- [x] Обучение модели
- [x] Создание sklearn Pipeline
- [x] Docker Batch
- [x] FastAPI и Docker Compose

### ДЗ2. MLflow, тестирование, CI и Streamlit

- [x] MLflow
- [x] Pytest
- [x] GitHub Actions
- [x] Streamlit

### Дополнительное задание

- [x] Статистическое сравнение моделей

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
- notebooks/03_mlflow.ipynb — регистрация и сравнение экспериментов.
- tests/ — автоматические тесты.
- pytest.ini — конфигурация Pytest.
- requirements-dz2.txt — зависимости второй части проекта.
- .github/workflows/tests.yml — автоматический запуск тестов.
- app.py — дашборд анализа предсказаний.
- src/export_predictions.py — генерация CSV с предсказаниями.
- notebooks/04_statistics.ipynb — статистическое
  сравнение моделей с помощью bootstrap.

## Настройка окружения для ДЗ2

Для второй части проекта используется Python 3.12.

```bash
python3.12 -m venv .venv-dz2
source .venv-dz2/bin/activate
pip install -r requirements-dz2.txt
```

## MLflow

Для регистрации ML-экспериментов используется MLflow.

Ноутбук `notebooks/03_mlflow.ipynb` содержит сравнение
двух конфигураций RandomForestRegressor.

Для каждого эксперимента сохраняются:

- гиперпараметры модели;
- метрики MAE, RMSE и R²;
- обученный sklearn Pipeline.

Результаты экспериментов хранятся локально
в директории `mlruns/`.

Для воспроизведения экспериментов необходимо
настроить доступ к S3 через файл `.env`
и выполнить все ячейки ноутбука.

Запуск отдельного сервера MLflow не требуется.


### Результаты экспериментов

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest Baseline | 104.3278 | 663.0519 | 0.1853 |
| Random Forest Regularized | 103.9703 | 667.2585 | 0.1749 |

Оба эксперимента успешно зарегистрированы в MLflow.
Проверена возможность загрузки сохранённого Pipeline.

## Тестирование

Для автоматического тестирования проекта
используется pytest.

Реализовано 8 тестов:

- загрузка данных из S3 с использованием mock;
- проверка предобработки признаков;
- проверка количества предсказаний;
- обработка неизвестных категорий;
- сохранение и загрузка Pipeline;
- проверка эндпоинта GET /health;
- проверка эндпоинта POST /predict;
- валидация некорректных запросов.

Тесты используют небольшой искусственный датасет
и не требуют доступа к S3, Docker или полного
обучения модели.

Запуск тестов:

```bash
pytest -v
```

## Continuous Integration

Для автоматической проверки проекта используется
GitHub Actions.

Workflow расположен в файле
`.github/workflows/tests.yml`.

При каждом push и pull request выполняются:

- подготовка окружения Ubuntu;
- установка Python 3.12;
- установка необходимых зависимостей;
- запуск автоматических тестов pytest.

CI не требует доступа к S3, секретных ключей,
Docker или работающего MLflow-сервера.

Результаты автоматических проверок доступны
во вкладке Actions на GitHub.


## Streamlit

Для анализа результатов инференса разработано
интерактивное приложение Streamlit.

В приложении реализованы:

- загрузка CSV с предсказаниями;
- описательная статистика;
- основные показатели распределения;
- гистограмма предсказаний;
- Boxplot;
- сравнение базовой и новой выборок.

### Подготовка данных

```bash
python -m src.export_predictions
```

Скрипт создаёт файлы `data/baseline.csv`
и `data/current.csv`.

Для демонстрации изменения распределений тестовая
выборка разделена по вместимости жилья.

### Запуск приложения

```bash
streamlit run app.py
```

Приложение доступно по адресу:

http://localhost:8501

Необходимо загрузить один или два CSV-файла,
содержащих числовой столбец `prediction`.

Для работы приложения не требуется Docker,
доступ к S3 или запущенный FastAPI.


## Дополнительное задание: статистическое сравнение моделей

Проведено сравнение двух конфигураций
RandomForestRegressor по метрике MAE.

Использован парный групповой bootstrap
с группировкой по listing_id.

Параметры исследования:

- количество итераций: 10000;
- доверительная вероятность: 95%;
- уровень значимости: 0.05;
- random seed: 42.

### Результаты

| Показатель | Значение |
|---|---:|
| MAE Baseline | 104.3278 |
| MAE Regularized | 103.9703 |
| Разница MAE | -0.3574 |
| Относительное улучшение | 0.3426% |
| Нижняя граница 95% CI | -1.9817 |
| Верхняя граница 95% CI | 1.2921 |
| p-value | 0.6657 |

Статистически значимого различия между моделями
не обнаружено.

Реализация исследования, формулировка гипотез,
визуализация bootstrap-распределения и описание
ограничений представлены в ноутбуке
`notebooks/04_statistics.ipynb`.

Для воспроизведения исследования необходимо
настроить окружение для ДЗ2, доступ к S3
и последовательно выполнить ячейки ноутбука.