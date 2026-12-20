import io

import numpy as np
import pandas as pd

import model_utils


class FakeS3:

    def __init__(self, csv_bytes):
        self.csv_bytes = csv_bytes
        self.calls = []

    def get_object(self, Bucket, Key):
        self.calls.append((Bucket, Key))
        return {"Body": io.BytesIO(self.csv_bytes)}


def test_read_data_from_s3_uses_env_and_returns_table(monkeypatch, raw_df):
    fake_s3 = FakeS3(raw_df.to_csv(index=False).encode("utf-8"))
    client_args = {}

    def fake_boto3_client(service_name, **kwargs):
        client_args["service_name"] = service_name
        client_args.update(kwargs)
        return fake_s3

    monkeypatch.setattr(model_utils.boto3, "client", fake_boto3_client)
    monkeypatch.setenv("KEY_ID", "test-key-id")
    monkeypatch.setenv("ACCESS_KEY", "test-access-key")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "folder/file.csv")

    df = model_utils.read_data_from_s3()

    assert fake_s3.calls == [("test-bucket", "folder/file.csv")]
    assert client_args["service_name"] == "s3"
    assert client_args["aws_access_key_id"] == "test-key-id"
    assert client_args["aws_secret_access_key"] == "test-access-key"
    pd.testing.assert_frame_equal(df, raw_df)


def test_prepare_data_removes_service_columns_and_target(prepared):
    X_train, X_val, X_test, y_train, y_val, y_test = prepared

    for X in (X_train, X_val, X_test):
        assert "listing_id" not in X.columns
        assert "snapshot_date" not in X.columns
        assert "price" not in X.columns
        assert X.shape[1] == 10 

def test_prepare_data_splits_do_not_overlap_and_match_targets(prepared):
    X_train, X_val, X_test, y_train, y_val, y_test = prepared

    assert set(X_train.index).isdisjoint(X_val.index)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_val.index).isdisjoint(X_test.index)

    assert X_train.index.equals(y_train.index)
    assert X_val.index.equals(y_val.index)
    assert X_test.index.equals(y_test.index)


def test_prepare_data_split_proportions(prepared):
    X_train, X_val, X_test, y_train, y_val, y_test = prepared

    assert 30 <= len(X_train) <= 36
    assert 8 <= len(X_val) <= 12
    assert 8 <= len(X_test) <= 12


def test_prepare_data_drops_rows_with_bad_price(raw_df):
    bad = raw_df.copy()
    bad.loc[0, "price"] = np.nan
    bad.loc[1, "price"] = 0 
    bad.loc[2, "price"] = -10

    parts = model_utils.prepare_data(bad)
    all_prices = pd.concat(parts[3:])

    assert all_prices.notna().all()
    assert (all_prices > 0).all()
    assert not {0, 1, 2} & set(all_prices.index)


def test_prepare_data_removes_price_outlier(raw_df):
    with_outlier = raw_df.copy()
    with_outlier.loc[10, "price"] = 100000

    parts = model_utils.prepare_data(with_outlier)
    all_prices = pd.concat(parts[3:])

    assert all_prices.max() < 100000
