import os
import io
import pickle
import boto3
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

def main():
    # Подключаемся к S3
    s3 = boto3.client(
        's3',
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name='ru-central1',
        aws_access_key_id=os.getenv("KEY_ID"),
        aws_secret_access_key=os.getenv("ACCESS_KEY")
    )
    
    bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    key = os.getenv("S3_KEY", "prepared/train.csv")
    obj = s3.get_object(Bucket=bucket, Key=key)
    df = pd.read_csv(io.BytesIO(obj['Body'].read()))
    
    df_clean = df.drop(columns=['listing_id', 'snapshot_date'])
    df_clean = df_clean.dropna(subset=['price'])
    df_clean = df_clean[df_clean['price'] > 0]
    
    X = df_clean.drop(columns=['price'])
    y = df_clean['price']
    
    # разделение на трейн, тест, валидацию
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    
    # выбросы
    q_low = y_train.quantile(0.01)
    q_high = y_train.quantile(0.99)
    
    mask_train = (y_train >= q_low) & (y_train <= q_high)
    X_train = X_train[mask_train]
    y_train = y_train[mask_train]
    
    mask_val = (y_val >= q_low) & (y_val <= q_high)
    X_val = X_val[mask_val]
    y_val = y_val[mask_val]
    
    mask_test = (y_test >= q_low) & (y_test <= q_high)
    X_test = X_test[mask_test]
    y_test = y_test[mask_test]

    numeric_features = X_train.select_dtypes(include=['number']).columns.tolist()
    categorical_features = X_train.select_dtypes(exclude=['number']).columns.tolist()
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', RandomForestRegressor(n_estimators=100, random_state=42))
    ])
    
    # обучение
    print("Обучаем модель...")
    pipeline.fit(X_train, y_train)
    
    y_val_pred = pipeline.predict(X_val)
    print(f"Validation MAE: {mean_absolute_error(y_val, y_val_pred):.2f}")
    print(f"Validation R2: {r2_score(y_val, y_val_pred):.2f}")
    
    y_test_pred = pipeline.predict(X_test)
    print(f"Test MAE: {mean_absolute_error(y_test, y_test_pred):.2f}")
    print(f"Test R2: {r2_score(y_test, y_test_pred):.2f}")
    
    model_path = os.getenv("MODEL_PATH", "/app/data/model.pkl")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    with open(model_path, 'wb') as f:
        pickle.dump(pipeline, f)
    print(f"Модель сохранена в {model_path}")

if __name__ == "__main__":
    main()