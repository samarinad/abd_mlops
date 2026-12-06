# abd_mlops

Домашняя работа 1 по MLOps.

## Автор
Самарина Дарья

## Описание проекта
Регрессия: предсказание цены аренды жилья (Airbnb) по характеристикам объявления: координаты, число гостей, спален, район, тип жилья.

Данные читаются напрямую из S3 (boto3). Предобработка и модель (RandomForestRegressor) объединены в sklearn Pipeline. Обучение запускается в Docker-контейнере через Docker Compose, готовая модель сохраняется в общий Docker volume.

## Данные
- Хранилище: Яндекс Облако (S3-совместимое), endpoint https://storage.yandexcloud.net
- Бакет: mlops26-course-bucket
- Файл: prepared/train.csv
- Целевая переменная: price

## Структура проекта
- 01_training.ipynb — обучение модели (ноутбук)
- 02_pipeline.ipynb — sklearn Pipeline и сохранение model.pkl (ноутбук)
- train.py — скрипт обучения: чтение из S3, обучение, оценка, сохранение model.pkl
- Dockerfile.train — образ для обучения
- compose.yaml — сервис train и общий volume model_data
- requirements.txt — зависимости
- .env.example - пример ключей
- app.py — FastAPI-приложение, POST /predict
- Dockerfile.api — образ для API

## Настройка S3
Ключи передаются через переменные окружения:

- KEY_ID — ключ доступа к S3
- ACCESS_KEY — секретный ключ

Перед запуском создайте в корне проекта файл .env:

KEY_ID=ваш_ключ_доступа
ACCESS_KEY=ваш_секретный_ключ


## Запуск обучения
    docker compose up --build

Контейнер train читает данные из S3, обучает модель, выводит метрики (MAE и R2 на validation и test), сохраняет model.pkl в volume model_data


## Запуск ноутбуков
Ноутбуки читают ключи из тех же переменных окружения. Задайте их в терминале и запустите Jupyter

```
  export KEY_ID=ваш_ключ_доступа
  export ACCESS_KEY=ваш_секретный_ключ
  jupyter lab
  ```

## Запуск API
Команда `docker compose up --build` запускает оба сервиса: сначала train обучает модель, затем api на порту 8000 и загружает готовую модель из volume

Пример запроса:

```
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"latitude": 51.43, "longitude": -0.16, "accommodates": 2, "bathrooms": 1, "bedrooms": 1, "beds": 1, "minimum_nights": 1, "neighbourhood_cleansed": "Wandsworth", "property_type": "Entire serviced apartment", "room_type": "Entire home/apt"}'
```

Ответ: `{"predicted_price": 141.40660000000003}`

Поля `bathrooms`, `bedrooms`, `beds`, `minimum_nights` необязательные
Остановка: `docker compose down`