"""Shared data, chronological validation and one-bar forecasting for notebooks and demo."""
from io import BytesIO

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

REQUIRED = ["Date", "Open", "High", "Low", "Close", "Volume"]
BASIC = REQUIRED[1:]
FULL = BASIC + ["MACD", "RSI", "BB_pband", "Return_Lag1", "Return_Lag2",
                "Dist_to_SMA10", "Dist_to_SMA20"]
BASELINE = "Giữ nguyên giá"
MODELS = [BASELINE, "Linear Regression", "Random Forest", "XGBoost", "LSTM", "TFT"]
LOOKBACK = 30
EPOCHS = 6


def clean_stock_data(df, ticker):
    if not set(REQUIRED).issubset(df.columns):
        raise ValueError(f"{ticker} cần các cột {', '.join(REQUIRED)}")
    df = df[REQUIRED].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df[BASIC] = df[BASIC].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    if (df[BASIC[:-1]] <= 0).any().any() or (df.Volume < 0).any():
        raise ValueError(f"{ticker} có giá hoặc khối lượng không hợp lệ.")
    return df.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)


def load_stock_csv(source, ticker=None):
    data = pd.read_csv(BytesIO(source) if isinstance(source, bytes) else source)
    data.columns = data.columns.str.strip()
    if "Date" not in data.columns:
        first = data.columns[0]
        marker = data[first].astype(str).str.lower().eq("date")
        if marker.any():
            data = data.loc[marker.idxmax() + 1:]
        data = data.rename(columns={first: "Date"})
    return clean_stock_data(data, ticker or "CSV")


def add_features(raw):
    df = raw.copy().sort_values("Date").reset_index(drop=True)
    close = df.Close
    ema = close.ewm(span=12, adjust=False, min_periods=12).mean() - close.ewm(
        span=26, adjust=False, min_periods=26).mean()
    df["MACD_Line"] = ema
    df["MACD_Signal"] = ema.ewm(span=9, adjust=False, min_periods=9).mean()
    df["MACD"] = ema - df.MACD_Signal
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    total = gain + loss
    df["RSI"] = (100 * gain / total).mask(total.eq(0), 50)
    for window in (10, 20, 30, 90):
        df[f"SMA_{window}"] = close.rolling(window).mean()
    std = close.rolling(20).std(ddof=0)
    df["BB_pband"] = ((close - df.SMA_20 + 2 * std) / (4 * std)).mask(std.eq(0), 0.5)
    df["Return"] = close.pct_change()
    for lag in (1, 2):
        df[f"Return_Lag{lag}"] = df.Return.shift(lag)
    for window in (10, 20):
        df[f"Dist_to_SMA{window}"] = close / df[f"SMA_{window}"] - 1
    df["Volatility_10"] = df.Return.rolling(10).std()
    df["Target_Date"] = df.Date.shift(-1)
    df["Target_Price"] = close.shift(-1)
    df["Target_Return"] = df.Target_Price / close - 1
    # Keep the final unlabeled row for live inference.
    return df.dropna(subset=FULL + ["SMA_90", "Volatility_10"]).reset_index(drop=True)


def split_indices(frame, *, relative=False):
    eligible = np.arange(LOOKBACK - 1, len(frame) - 1)
    if len(eligible) < 70:
        raise ValueError(f"Cần ít nhất 189 nến sạch cho SMA90, cửa sổ 30 và 70 mẫu có nhãn. Hiện có {len(eligible)} mẫu.")
    dates = frame.Date
    if relative:
        val_start = dates.iloc[eligible[int(.65 * len(eligible))]]
        test_start = dates.iloc[eligible[int(.80 * len(eligible))]]
    else:
        val_start = pd.Timestamp("2020-01-01", tz=dates.dt.tz)
        test_start = pd.Timestamp("2022-01-01", tz=dates.dt.tz)
    origins, targets = dates.iloc[eligible], frame.Target_Date.iloc[eligible]
    train = eligible[targets < val_start]
    val = eligible[(origins >= val_start) & (targets < test_start)]
    test = eligible[origins >= test_start]
    pretest = eligible[targets < test_start]
    if min(len(train), len(val), len(test)) < 2:
        raise ValueError("Thiếu lịch sử cho train/validation/test theo các mốc đã chọn.")
    return train, val, pretest, test


def tabular_estimator(model_name, tuned=False):
    if model_name == "Linear Regression":
        return LinearRegression()
    if model_name == "Random Forest":
        params = dict(n_estimators=300, max_depth=10, min_samples_split=5,
                      min_samples_leaf=2) if tuned else {}
        return RandomForestRegressor(random_state=42, n_jobs=4, **params)
    if model_name == "XGBoost":
        from xgboost import XGBRegressor
        params = dict(n_estimators=300, max_depth=4, learning_rate=.03,
                      subsample=.85, colsample_bytree=.85) if tuned else {}
        return XGBRegressor(objective="reg:squarederror", random_state=42, n_jobs=4, **params)
    raise ValueError(f"Mô hình chưa được hỗ trợ: {model_name}")


def predict(frame, model_name, feature_set, tuned, train, forecast, epochs=EPOCHS,
            importance=None, *, patience=None, history=None):
    if model_name == BASELINE:
        return np.zeros(len(forecast))
    cols = {"Basic": BASIC, "Full": FULL}[feature_set]
    data = frame[cols].to_numpy()
    scaler = StandardScaler()
    # Include only information observed within the fit period, including context.
    scaler.fit(data[:train[-1] + 1])
    x = scaler.transform(data)
    y = frame.Target_Return.to_numpy()
    if model_name in ("LSTM", "TFT"):
        from stock_sequence import fit_predict
        return fit_predict(model_name, x, y, train, forecast, LOOKBACK, tuned, epochs,
                           validation_close=frame.Close.to_numpy()[forecast] if patience else None,
                           patience=patience, history=history)
    model = tabular_estimator(model_name, tuned)
    model.fit(x[train], y[train])
    if importance is not None and hasattr(model, "feature_importances_"):
        importance.update(zip(cols, model.feature_importances_))
    return model.predict(x[forecast])


def evaluate(frame, idx, returns):
    rows = frame.iloc[idx]
    actual = rows.Target_Price.to_numpy()
    prices = rows.Close.to_numpy() * (1 + returns)
    true_return = rows.Target_Return.to_numpy()
    difference = prices - actual
    report = dict(N=len(idx), MAE=mean_absolute_error(actual, prices),
                  RMSE=np.sqrt(mean_squared_error(actual, prices)),
                  MAPE=100 * np.mean(np.abs(difference / actual)),
                  R2=r2_score(actual, prices), R2_Return=r2_score(true_return, returns),
                  Return_MAE_pp=100 * np.mean(np.abs(returns - true_return)),
                  Direction_pct=100 * np.mean(np.sign(returns) == np.sign(true_return)),
                  Always_up_pct=100 * np.mean(true_return > 0))
    detail = pd.DataFrame(dict(Origin_Date=rows.Date, Date=rows.Target_Date,
                               Close_Today=rows.Close, Actual_Close_Next=actual,
                               Predicted_Close_Next=prices, Predicted_Return_pct=100 * returns,
                               Error=difference)).reset_index(drop=True)
    return report, detail


def configurations(name):
    if name == BASELINE:
        return [("Basic", False)]
    if name in ("TFT", "Linear Regression"):
        return [("Basic", False), ("Full", False)]
    return [("Basic", False), ("Full", False), ("Full", True)]


def experiment(frame, *, relative=False, models=MODELS, epochs=EPOCHS, patience=None,
               learning_curves=None):
    train, val, pretest, test = split_indices(frame, relative=relative)
    validation, final, predictions, importances = [], [], {}, {}
    for name in models:
        for features, tuned in configurations(name):
            trace = []
            stopping = patience if name in ("LSTM", "TFT") else None
            pred = predict(frame, name, features, tuned, train, val, epochs,
                           patience=stopping, history=trace)
            scores, _ = evaluate(frame, val, pred)
            selection = {}
            if trace:
                curve = pd.DataFrame(trace).assign(Model=name, Features=features, Tuned=tuned)
                best = curve.loc[curve.Val_RMSE.idxmin()]
                if not np.isclose(scores["RMSE"], best.Val_RMSE):
                    raise AssertionError("Restored checkpoint differs from its validation score.")
                selection = dict(Best_epoch=int(best.Epoch), Epochs_run=len(curve))
                if learning_curves is not None:
                    learning_curves.append(curve)
            validation.append(dict(Model=name, Features=features, Tuned=tuned, **selection, **scores))
    validation = pd.DataFrame(validation)
    locked = validation.loc[validation.groupby("Model", sort=False).RMSE.idxmin()]
    champion = locked.loc[locked.RMSE.idxmin(), "Model"]
    for row in locked.itertuples():
        importance = {}
        indices = np.r_[pretest, test]
        fit_epochs = int(row.Best_epoch) if patience and row.Model in ("LSTM", "TFT") else epochs
        pred = predict(frame, row.Model, row.Features, row.Tuned, pretest, indices, fit_epochs, importance)
        train_scores, _ = evaluate(frame, pretest, pred[:len(pretest)])
        scores, detail = evaluate(frame, test, pred[len(pretest):])
        final.append(dict(Model=row.Model, Features=row.Features, Tuned=row.Tuned,
                          **({"Best_epoch": getattr(row, "Best_epoch", np.nan),
                              "Epochs_run": getattr(row, "Epochs_run", np.nan)} if patience else {}),
                          Selected=row.Model == champion, Val_RMSE=row.RMSE,
                          Fit_RMSE=train_scores["RMSE"], **scores))
        predictions[row.Model] = detail
        if importance:
            importances[row.Model] = pd.Series(importance).sort_values(ascending=False)
    return validation, pd.DataFrame(final), predictions, importances
