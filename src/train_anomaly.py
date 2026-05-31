from __future__ import annotations

from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning

from utils import (
    MODEL_DIR, OUTPUT_DIR, FEATURE_COLUMNS,
    load_dataset, add_time_features, time_split, build_events, evaluate_detection,
    make_windows, save_json, normalize_scores
)

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


MODEL_VERSION = "iforest_v2"
MODEL_BUNDLE_PATH = MODEL_DIR / "anomaly_model_bundle_iforest_v2.joblib"
LEGACY_MODEL_PATH = MODEL_DIR / "isolation_forest_iforest_v1.joblib"


def train_isolation_forest() -> dict:
    print("=" * 60)
    print("🏋️ TRAINING ISOLATION FOREST - ANOMALY DETECTION")
    print("=" * 60)
    
    df = add_time_features(load_dataset())
    train_df, test_df = time_split(df, train_ratio=0.65)

    print(f"\n📊 Dữ liệu train: {len(train_df)} dòng")
    print(f"📊 Dữ liệu test: {len(test_df)} dòng")

    # Trong anomaly detection thực tế, nếu có nhãn thì train trên giai đoạn bình thường.
    train_normal = train_df[train_df["label"] == 0].copy()
    if len(train_normal) < 50:
        train_normal = train_df.copy()
    
    print(f"✅ Train trên {len(train_normal)} dữ liệu bình thường (label=0)")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("detector", IsolationForest(
            n_estimators=200,
            contamination=0.02,  # Giảm từ 0.04 xuống 0.02 để bớt nhạy
            random_state=42
        ))
    ])
    pipeline.fit(train_normal[FEATURE_COLUMNS])

    # ===== SỬA LỖI THRESHOLD =====
    # IsolationForest trả về: 
    # - score_samples: càng cao càng bình thường, càng thấp càng bất thường
    # - decision_function: tương tự, càng cao càng bình thường
    
    # Lấy raw scores từ train_normal (dữ liệu bình thường)
    train_raw_scores = pipeline.named_steps["detector"].score_samples(
        pipeline.named_steps["scaler"].transform(train_normal[FEATURE_COLUMNS])
    )
    
    # Đảo ngược để score cao = bất thường (dễ hiểu hơn cho người dùng)
    # anomaly_score = -score_samples, càng cao càng bất thường
    train_anomaly_scores = -train_raw_scores
    
    score_min = float(np.min(train_anomaly_scores))
    score_max = float(np.max(train_anomaly_scores))
    
    # Chuẩn hóa về [0, 1] để dễ hiểu (0 = bình thường, 1 = bất thường)
    train_scores_norm = (train_anomaly_scores - score_min) / (score_max - score_min + 1e-8)
    
    # ===== QUAN TRỌNG: Chọn threshold để phân loại =====
    # Dùng percentile 95% trên dữ liệu bình thường 
    # (chỉ 5% dữ liệu bình thường vượt ngưỡng này)
    # NẾU VẪN CÒN NHẠY, CÓ THỂ TĂNG LÊN 98% hoặc 99%
    threshold_percentile = 97  # Tăng từ 96 lên 97 để bớt nhạy
    threshold = float(np.percentile(train_scores_norm, threshold_percentile))
    
    print(f"\n📈 Thông số threshold:")
    print(f"   - Score min (train): {score_min:.4f}")
    print(f"   - Score max (train): {score_max:.4f}")
    print(f"   - Threshold (percentile {threshold_percentile}%): {threshold:.4f}")
    print(f"   → Chỉ {100-threshold_percentile}% dữ liệu bình thường bị báo anomaly")

    # ===== TEST TRÊN DỮ LIỆU KIỂM TRA =====
    test_raw_scores = pipeline.named_steps["detector"].score_samples(
        pipeline.named_steps["scaler"].transform(test_df[FEATURE_COLUMNS])
    )
    test_anomaly_scores = -test_raw_scores
    test_scores_norm = (test_anomaly_scores - score_min) / (score_max - score_min + 1e-8)

    test_result = test_df.copy()
    test_result["anomaly_score_raw"] = test_anomaly_scores
    test_result["anomaly_score"] = test_scores_norm  # Score 0-1, càng cao càng bất thường
    test_result["is_anomaly"] = (test_result["anomaly_score"] >= threshold).astype(int)
    test_result["model_version"] = MODEL_VERSION

    # ===== ĐÁNH GIÁ =====
    metrics = evaluate_detection(test_result["label"], test_result["is_anomaly"])
    
    # Thêm thông tin chi tiết
    metrics.update({
        "threshold": float(round(threshold, 4)),
        "threshold_percentile": threshold_percentile,
        "score_min_train": float(round(score_min, 6)),
        "score_max_train": float(round(score_max, 6)),
        "train_rows": int(len(train_df)),
        "train_normal_rows": int(len(train_normal)),
        "test_rows": int(len(test_df)),
        "test_anomaly_count": int(test_result["is_anomaly"].sum()),
        "test_true_anomaly_count": int(test_df["label"].sum()),
        "model_type": "IsolationForest",
        "model_version": MODEL_VERSION,
        "threshold_policy": f"Threshold = {threshold_percentile}th percentile of normal training data",
        "note": "Anomaly score từ 0-1 (càng cao càng bất thường). is_anomaly = score >= threshold"
    })

    # ===== LƯU MODEL BUNDLE =====
    model_bundle = {
        "pipeline": pipeline,
        "feature_columns": FEATURE_COLUMNS,
        "score_min": score_min,
        "score_max": score_max,
        "threshold": threshold,
        "model_version": MODEL_VERSION,
        "threshold_policy": metrics["threshold_policy"]
    }

    joblib.dump(model_bundle, MODEL_BUNDLE_PATH)
    joblib.dump(pipeline, LEGACY_MODEL_PATH)

    # ===== LƯU KẾT QUẢ =====
    save_json(metrics, OUTPUT_DIR / "iforest_metrics.json")
    test_result.to_csv(OUTPUT_DIR / "iforest_test_predictions.csv", index=False)

    # Tạo event log
    events = build_events(test_result, threshold=threshold)
    events.to_csv(OUTPUT_DIR / "anomaly_event_log.csv", index=False)

    print("\n" + "=" * 60)
    print("📊 KẾT QUẢ ISOLATION FOREST")
    print("=" * 60)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    
    # Thêm phân tích nhanh
    print(f"\n📌 Phân tích nhanh:")
    print(f"   - Precision: {metrics.get('precision', 0):.4f} (cảnh báo đúng trên tổng cảnh báo)")
    print(f"   - Recall: {metrics.get('recall', 0):.4f} (bắt được anomaly thật)")
    print(f"   - Nếu Precision thấp: model báo sai nhiều (false alarm)")
    print(f"   - Nếu Recall thấp: model bỏ sót anomaly nguy hiểm")
    
    print(f"\n✅ Đã lưu model bundle: {MODEL_BUNDLE_PATH}")
    print(f"✅ Đã lưu event log: {OUTPUT_DIR / 'anomaly_event_log.csv'}")
    
    return metrics


def train_neural_autoencoder_demo(window_size: int = 24) -> dict:
    """Optional neural-network demo with sklearn MLPRegressor.

    Đây không phải LSTM và cũng không phải forecasting.
    Mục tiêu là giúp sinh viên hiểu ý tưởng autoencoder:
    input window -> reconstructed window -> reconstruction MSE -> anomaly_score.
    """
    print("\n" + "=" * 60)
    print("🤖 NEURAL AUTOENCODER DEMO")
    print("=" * 60)
    
    df = add_time_features(load_dataset())
    train_df, test_df = time_split(df, train_ratio=0.65)

    train_normal_values = train_df.loc[train_df["label"] == 0, "value"].values
    if len(train_normal_values) < window_size + 10:
        train_normal_values = train_df["value"].values

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_normal_values.reshape(-1, 1)).ravel()
    test_scaled = scaler.transform(test_df["value"].values.reshape(-1, 1)).ravel()

    X_train = make_windows(train_scaled, window_size=window_size)
    X_test = make_windows(test_scaled, window_size=window_size)

    ae = MLPRegressor(
        hidden_layer_sizes=(16, 6, 16),
        activation="relu",
        solver="adam",
        max_iter=250,
        random_state=42,
        early_stopping=True,
        n_iter_no_change=25
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        ae.fit(X_train, X_train)

    reconstructed = ae.predict(X_test)
    reconstruction_mse = ((X_test - reconstructed) ** 2).mean(axis=1)

    # Threshold AE từ train reconstruction error
    train_reconstructed = ae.predict(X_train)
    train_mse = ((X_train - train_reconstructed) ** 2).mean(axis=1)
    threshold_percentile = 97
    threshold = float(np.quantile(train_mse, threshold_percentile / 100))

    pred = (reconstruction_mse >= threshold).astype(int)

    aligned = test_df.iloc[window_size - 1:].copy().reset_index(drop=True)
    aligned["reconstruction_mse"] = reconstruction_mse
    aligned["is_anomaly_ae"] = pred

    metrics = evaluate_detection(aligned["label"], aligned["is_anomaly_ae"])
    metrics.update({
        "threshold_mse": float(round(threshold, 6)),
        "threshold_percentile": threshold_percentile,
        "model_type": "MLPRegressor Autoencoder demo",
        "window_size": int(window_size),
        "mse_mean": float(round(float(reconstruction_mse.mean()), 6)),
        "mse_max": float(round(float(reconstruction_mse.max()), 6)),
        "threshold_policy": f"Threshold = {threshold_percentile}th percentile of train reconstruction MSE",
        "note": "MSE cao nghĩa là model tái tạo window kém, có khả năng bất thường."
    })

    joblib.dump(
        {"scaler": scaler, "autoencoder": ae, "window_size": window_size, "threshold": threshold},
        MODEL_DIR / "mlp_autoencoder_demo.joblib"
    )
    save_json(metrics, OUTPUT_DIR / "autoencoder_metrics.json")
    aligned.to_csv(OUTPUT_DIR / "autoencoder_test_predictions.csv", index=False)

    print("\n📊 KẾT QUẢ AUTOENCODER")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


if __name__ == "__main__":
    print("\n🚀 BẮT ĐẦU TRAINING...")
    print("=" * 60)
    
    train_isolation_forest()
    train_neural_autoencoder_demo()
    
    print("\n" + "=" * 60)
    print("✅ HOÀN THÀNH TRAINING!")
    print("=" * 60)
    print("\n🔧 Các bước tiếp theo:")
    print("   1. Chạy server: cd web_app && uvicorn app:app --reload")
    print("   2. Mở browser: http://localhost:8000")
    print("   3. Chọn tình huống 'Bình thường' và kiểm tra kết quả")