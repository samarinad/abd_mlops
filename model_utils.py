import os
import io
import pickle
import boto3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


def read_data_from_s3():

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
    return pd.read_csv(io.BytesIO(obj['Body'].read()))


def prepare_data(df):

    df_clean = df.drop(columns=['listing_id', 'snapshot_date'])
    df_clean = df_clean.dropna(subset=['price'])
    df_clean = df_clean[df_clean['price'] > 0]

    X = df_clean.drop(columns=['price'])
    y = df_clean['price']

    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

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

    return X_train, X_val, X_test, y_train, y_val, y_test


def build_pipeline(X_train, n_estimators=100, **model_params):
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

    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', RandomForestRegressor(n_estimators=n_estimators, random_state=42, **model_params))
    ])


def evaluate(pipeline, X, y):
    y_pred = pipeline.predict(X)
    return {
        "mae": mean_absolute_error(y, y_pred),
        "r2": r2_score(y, y_pred),
    }


def save_model(pipeline, model_path):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, 'wb') as f:
        pickle.dump(pipeline, f)
