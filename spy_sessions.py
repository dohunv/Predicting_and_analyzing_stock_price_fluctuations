"""Direct forecasts of the next three session-to-session SPY log returns."""
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from stock_forecast import BASELINE, LOOKBACK, split_indices, tabular_estimator
from stock_sequence import LSTMRegressor, OneStepTFT

STEPS = 3


def session_inputs(frame, *, short_term=False):
    price = frame.Close
    features = pd.DataFrame({
        "return": np.log(price).diff(), "gap": np.log(frame.Open / price.shift()),
        "intraday": np.log(price / frame.Open), "range": np.log(frame.High / frame.Low),
        "volume_rel": np.log1p(frame.Volume) - np.log1p(frame.Volume.rolling(20).median()),
        "momentum_5": np.log(price / price.shift(5)),
        "distance_20": frame.Dist_to_SMA20, "rsi": frame.RSI / 100,
        "macd_rel": frame.MACD / price, "volatility": frame.Volatility_10,
    })
    if short_term:
        log_return = features["return"]
        spread = frame.High - frame.Low
        features["close_location"] = (2 * (price - frame.Low) / spread.where(spread > 0) - 1).mask(spread.eq(0), 0)
        features["return_to_vol"] = log_return / log_return.rolling(10).std().clip(lower=1e-8)
        features["momentum_3"] = np.log(price / price.shift(3))
        features["vol_ratio"] = log_return.rolling(5).std() / log_return.rolling(15).std().clip(lower=1e-8)
    # A lookback window must contain only fully observed inputs.
    leg = np.log(price).diff()
    targets = np.column_stack([leg.shift(-h) for h in range(1, STEPS + 1)])
    return features, targets


def session_splits(frame, features, targets, *, relative=False):
    train, val, pretest, test = split_indices(frame, relative=relative)
    first = features.notna().all(axis=1).rolling(LOOKBACK).sum().eq(LOOKBACK).to_numpy()
    dates3 = frame.Date.shift(-STEPS)
    val_start = frame.Date.iloc[val[0]]
    test_start = frame.Date.iloc[test[0]]
    train = train[first[train] & (dates3.iloc[train] < val_start).to_numpy()]
    val = val[first[val] & (dates3.iloc[val] < test_start).to_numpy()]
    pretest = pretest[first[pretest] & (dates3.iloc[pretest] < test_start).to_numpy()]
    if min(len(train), len(val), len(test) - STEPS + 1) < 2:
        raise ValueError("Lịch sử quá ngắn để chia train, validation và test cho cả ba phiên.")
    assert np.isfinite(targets[np.r_[train, val, pretest]]).all()
    assert first[test].all()
    return train, val, pretest, test


def _fit(name, features, targets, fit, predict_at, epochs, patience=None, *,
         origin_vol=None, lookback=LOOKBACK, learning_rate=.001):
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    scaler = StandardScaler().fit(features.iloc[:fit[-1] + 1].dropna())
    x = torch.as_tensor(scaler.transform(features), dtype=torch.float32, device=device)
    if not 1 <= lookback <= LOOKBACK:
        raise ValueError(f"lookback must be between 1 and {LOOKBACK} for this split.")
    windows = x.unfold(0, lookback, 1).transpose(1, 2)
    adaptive = origin_vol is not None
    if adaptive:
        # Volatility through the origin only. Fit bounds on training origins.
        lo, hi = np.quantile(origin_vol[fit], [.05, .95])
        scale = np.clip(origin_vol, max(lo, 1e-8), max(hi, 1e-8))[:, None]
        prediction_scale = scale[predict_at]
    else:
        scale = targets[fit].std(axis=0).clip(min=1e-8)
        prediction_scale = scale
    y = torch.as_tensor(targets / scale, dtype=torch.float32, device=device)
    train = torch.as_tensor(fit, device=device)
    query = torch.as_tensor(predict_at, device=device)
    positive = (y[train] > 0).sum(0)
    negative = (y[train] < 0).sum(0)
    counts = positive + negative
    if (positive * negative == 0).any():
        raise ValueError("Training history needs both rising and falling sessions.")
    up_weight, down_weight = counts / (2 * positive), counts / (2 * negative)
    if name == "LSTM":
        model = LSTMRegressor(x.shape[1], tuned=True, outputs=STEPS * (2 if adaptive else 1))
    elif name == "TFT":
        model = OneStepTFT(x.shape[1], outputs=STEPS, channels=2 if adaptive else 1)
    else:
        raise ValueError(name)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    def components(raw):
        pairs = raw.reshape(-1, STEPS, 2)
        logits = pairs[..., 0]
        amplitude = nn.functional.softplus(pairs[..., 1])
        point = torch.tanh(logits / 2) * amplitude
        return logits, amplitude, point

    def objective(raw, actual):
        if adaptive:
            logits, amplitude, pred = components(raw)
        else:
            pred = raw
            # Original fixed temperature in units of training return standard deviation.
            logits = pred / .15
        weight = torch.where(actual > 0, up_weight, down_weight) * (actual != 0)
        direction_loss = nn.functional.binary_cross_entropy_with_logits(
            logits, (actual > 0).float(), weight=weight, reduction="sum") / weight.sum().clamp_min(1)
        leg_loss = nn.functional.smooth_l1_loss(pred, actual)
        if not adaptive:
            return leg_loss + direction_loss
        # Cumulative log errors correspond to the three endpoint prices;
        # divide by sqrt(h) to give comparable weight to each horizon.
        root_h = torch.arange(1, STEPS + 1, device=device).sqrt()
        path_error = (pred - actual).cumsum(dim=1) / root_h
        path_loss = nn.functional.smooth_l1_loss(path_error, torch.zeros_like(path_error))
        amplitude_loss = nn.functional.smooth_l1_loss(amplitude, actual.abs())
        return direction_loss + .5 * (leg_loss + path_loss) + .25 * amplitude_loss

    def output(indices):
        model.eval()
        with torch.inference_mode():
            return torch.cat([model(windows[b - lookback + 1]) for b in indices.split(256)])

    best_loss, best_epoch = np.inf, None
    trace = []
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train[torch.randperm(len(train), device=device)].split(128):
            optimizer.zero_grad()
            loss = objective(model(windows[batch - lookback + 1]), y[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        if patience:
            value = objective(output(query), y[query]).item()
            if not np.isfinite(value):
                raise ValueError("Nonfinite validation loss")
            trace.append(value)
            if value < best_loss:
                best_loss, best_epoch = value, epoch
            elif epoch - best_epoch >= patience:
                break
    if patience:
        return best_epoch, trace
    forecast = output(query)
    if adaptive:
        forecast = components(forecast)[2]
    return forecast.cpu().numpy() * prediction_scale


def _tabular_returns(name, features, targets, fit, query):
    if name == BASELINE:
        return np.zeros((len(query), STEPS))
    # Each regressor sees the same origin features and learns its own future leg.
    # Both feature scaling and all three target columns use only pre-test fit rows.
    scaler = StandardScaler().fit(features.iloc[fit])
    x_train = scaler.transform(features.iloc[fit])
    x_query = scaler.transform(features.iloc[query])
    legs = []
    for j in range(STEPS):
        model = tabular_estimator(name, tuned=True)
        model.fit(x_train, targets[fit, j])
        legs.append(model.predict(x_query))
    return np.column_stack(legs)


def run_sessions(frame, max_epochs=100, patience=12, *, models=("LSTM", "TFT"), relative=False, include_pending=False,
                 volatility_heads=False, lookback=LOOKBACK, learning_rate=.001, short_term=False, return_scale=1.):
    if not np.isfinite(return_scale) or return_scale <= 0:
        raise ValueError("return_scale must be finite and positive.")
    features, targets = session_inputs(frame, short_term=short_term)
    train, val, pretest, test = session_splits(frame, features, targets, relative=relative)
    origin_vol = None
    if volatility_heads:
        origin_vol = np.log(frame.Close).diff().rolling(20).std().to_numpy()
    forecasts, selection, latest = [], [], []
    query = np.r_[test, len(frame) - 1]
    for name in models:
        training = dict(Last_fit_target=frame.Date.iloc[pretest[-1] + STEPS])
        if name in ("LSTM", "TFT"):
            settings = dict(origin_vol=origin_vol, lookback=lookback, learning_rate=learning_rate)
            best, trace = _fit(name, features, targets, train, val, max_epochs, patience, **settings)
            training.update(Best_epoch=best, Epochs_run=len(trace), Val_loss=trace[best - 1])
            log_returns = return_scale * _fit(name, features, targets, pretest, query, best, **settings)
        else:
            log_returns = _tabular_returns(name, features, targets, pretest, query)
        selection.append(dict(Model=name, **training))
        prices = frame.Close.to_numpy()[query, None] * np.exp(np.cumsum(log_returns, axis=1))
        for j in range(STEPS):
            step = j + 1
            origin = test if include_pending else test[test + step < len(frame)]
            n = len(origin)
            forecasts.append(pd.DataFrame(dict(
                Model=name, Step=step, Origin=frame.Date.iloc[origin].to_numpy(),
                Target=frame.Date.shift(-step).iloc[origin].to_numpy(),
                Origin_close=frame.Close.to_numpy()[origin],
                Actual_price=frame.Close.shift(-step).to_numpy()[origin], Pred_price=prices[:n, j],
                Actual_leg=targets[origin,j], Pred_leg=log_returns[:n,j])))
            latest.append(dict(Model=name, Origin=frame.Date.iloc[-1], Step=step,
                               Pred_price=prices[-1,j], Pred_return_pct=100*np.expm1(log_returns[-1,j])))
    return pd.concat(forecasts, ignore_index=True), pd.DataFrame(selection), pd.DataFrame(latest)
