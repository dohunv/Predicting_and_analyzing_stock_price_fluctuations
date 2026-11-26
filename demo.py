from datetime import datetime

from sklearn.metrics import r2_score

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path
import exchange_calendars as xcals
from spy_sessions import STEPS, run_sessions
from stock_forecast import (BASELINE, MODELS, REQUIRED, LOOKBACK, add_features,
                            clean_stock_data, experiment, load_stock_csv, predict)

try:
    import yfinance as yf
except Exception:
    yf = None

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None


# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="StockVision AI Realtime",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =====================================================
# STYLE
# =====================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: #f4f7fb; color: #0f172a; }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
        border-right: 1px solid rgba(255,255,255,0.1);
    }

    /* Chỉ đổi màu chữ tiêu đề / label trong sidebar */
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] h5,
section[data-testid="stSidebar"] h6,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] {
    color: #f8fafc !important;
}

/* Ô nhập liệu */
section[data-testid="stSidebar"] .stTextInput input {
    background-color: #ffffff !important;
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
    border-radius: 12px !important;
}

/* Placeholder trong ô nhập */
section[data-testid="stSidebar"] .stTextInput input::placeholder {
    color: #6b7280 !important;
    -webkit-text-fill-color: #6b7280 !important;
    opacity: 1 !important;
}

/* Selectbox / dropdown */
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #111827 !important;
    border-radius: 12px !important;
}

/* Chữ bên trong selectbox */
section[data-testid="stSidebar"] div[data-baseweb="select"] input {
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] span {
    color: #111827 !important;
}

/* Placeholder của selectbox */
section[data-testid="stSidebar"] div[data-baseweb="select"] input::placeholder {
    color: #6b7280 !important;
    -webkit-text-fill-color: #6b7280 !important;
    opacity: 1 !important;
}

/* Danh sách xổ xuống */
div[role="listbox"],
div[role="option"] {
    background-color: #ffffff !important;
    color: #111827 !important;
}

div[role="option"] * {
    color: #111827 !important;
}

/* Ô multiselect / no results */
section[data-testid="stSidebar"] .stMultiSelect div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #111827 !important;
}
    .hero {
        background: linear-gradient(135deg, #ffffff 0%, #eff6ff 60%, #fefce8 100%);
        border: 1px solid #e5e7eb;
        border-radius: 26px;
        padding: 24px 28px;
        box-shadow: 0 18px 40px rgba(15, 23, 42, 0.08);
        margin-bottom: 18px;
    }
    .hero h1 {
        margin: 0;
        font-size: 38px;
        font-weight: 800;
        letter-spacing: -0.04em;
        color: #0f172a;
    }
    .hero p {
        margin-top: 8px;
        color: #475569;
        font-size: 16px;
        line-height: 1.6;
    }
    .card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 22px;
        padding: 18px 20px;
        box-shadow: 0 12px 28px rgba(15, 23, 42, 0.06);
        margin-bottom: 16px;
    }
    .note {
        background: #fff7ed;
        color: #9a3412;
        border: 1px solid #fed7aa;
        border-radius: 16px;
        padding: 12px 14px;
        font-size: 14px;
        line-height: 1.5;
    }
    .good { color: #16a34a; font-weight: 800; }
    .bad { color: #dc2626; font-weight: 800; }
    .neutral { color: #2563eb; font-weight: 800; }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 18px;
        padding: 12px;
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.05);
    }
    .stTabs [data-baseweb="tab"] {
        background: #ffffff;
        border-radius: 14px;
        border: 1px solid #e5e7eb;
        padding: 10px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>📈 StockVision AI Realtime</h1>
        <p>Dự báo ba phiên giao dịch kế tiếp và đối chiếu từng mức giá với giá đóng cửa thực tế.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =====================================================
# HELPER FUNCTIONS
# =====================================================
US_TICKERS = {"SPY", "AAPL", "MSFT", "NVDA", "TSLA", "VFS"}
TSLA_TEST_SOURCE = "TSLA 5 năm (bản test)"
TSLA_RESULTS_DIR = Path(__file__).parent / "ket_qua_TSLA"
TSLA_THRESHOLD_VARIANT = "Hiệu chỉnh ngưỡng (so sánh trước–sau)"
BEFORE_THRESHOLD = "Trước hiệu chỉnh ngưỡng"
AFTER_THRESHOLD = "Sau hiệu chỉnh ngưỡng"


def normalize_ticker_list(text: str):
    tickers = []
    for item in text.replace(";", ",").replace(" ", ",").split(","):
        t = item.strip().upper()
        if t and t not in tickers:
            tickers.append(t)
    return tickers


@st.cache_data(show_spinner=False, ttl=15)
def download_yahoo_data(ticker: str, period: str, interval: str):
    if yf is None:
        raise RuntimeError("Chưa cài yfinance. Hãy chạy: py -m pip install yfinance")

    df = yf.download(
        ticker,
        period=period,
        interval=interval,
        progress=False,
        auto_adjust=True,
        threads=False,
    )

    if df is None or df.empty:
        raise ValueError(f"Không tải được dữ liệu cho mã {ticker}.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]

    df = df.reset_index()
    if "Datetime" in df.columns:
        df = df.rename(columns={"Datetime": "Date"})
    elif "Date" not in df.columns:
        df = df.rename(columns={df.columns[0]: "Date"})

    if "Adj Close" in df.columns and "Close" not in df.columns:
        df = df.rename(columns={"Adj Close": "Close"})

    df = df[[c for c in REQUIRED if c in df.columns]].copy()
    clean = clean_stock_data(df, ticker)
    now = pd.Timestamp.now(tz="UTC")
    # Discard a possibly unfinished Yahoo bar. Daily unknown markets use only prior dates.
    if interval == "1d":
        last = pd.Timestamp(clean.Date.iloc[-1]).date()
        if ticker in US_TICKERS:
            cal = xcals.get_calendar("XNYS")
            if cal.is_session(str(last)) and now < cal.session_close(str(last)):
                clean = clean.iloc[:-1]
        elif ticker.endswith(".VN"):
            local_now = now.tz_convert("Asia/Ho_Chi_Minh")
            if last == local_now.date() and local_now.hour < 16:
                clean = clean.iloc[:-1]
        elif last >= now.tz_convert("Etc/GMT+12").date():
            clean = clean.iloc[:-1]
    else:
        times = clean.Date
        if times.dt.tz is None:
            raise ValueError("Thiếu múi giờ của nến trong ngày.")
        clean = clean.loc[times.dt.tz_convert("UTC") + pd.Timedelta(interval.replace("m", "min")) <= now]
    return clean


@st.cache_data(show_spinner=False, max_entries=48)
def train_and_predict_next(frame, model_name):
    # Daily CSVs with sufficient history follow the notebook's calendar split.
    relative = not (len(frame) and frame.Date.iloc[0].year < 2019 and frame.Date.iloc[-1].year > 2022)
    models = [BASELINE] if model_name == BASELINE else [BASELINE, model_name]
    _, scores, details, _ = experiment(frame, relative=relative, models=models)
    chosen = scores.loc[scores.Model.eq(model_name)].iloc[0]
    metrics = chosen.to_dict()
    metrics["Baseline_RMSE"] = scores.loc[scores.Model.eq(BASELINE), "RMSE"].item()
    metrics["Split"] = "65/15/20" if relative else "2020/2022"
    fit_idx = np.arange(LOOKBACK - 1, len(frame) - 1)
    last = frame.iloc[-1]
    ret = float(predict(frame, model_name, chosen.Features, chosen.Tuned,
                        fit_idx, np.array([len(frame) - 1]))[0])
    info = dict(last_date=last.Date, last_close=last.Close, next_close=last.Close * (1 + ret),
                next_return_pct=100 * ret, RSI=last.RSI, SMA_30=last.SMA_30,
                SMA_90=last.SMA_90, Volatility_10=last.Volatility_10)
    backtest = details[model_name].copy()
    backtest["Error_%"] = 100 * backtest.Error / backtest.Actual_Close_Next
    return backtest, metrics, info


@st.cache_data(show_spinner=False, max_entries=16)
def forecast_three_sessions(frame, model_name, volatility_heads=False):
    if frame.Date.dt.normalize().duplicated().any():
        raise ValueError("Dự báo ba phiên cần dữ liệu ngày, mỗi phiên một dòng OHLCV.")
    relative = not (len(frame) and frame.Date.iloc[0].year < 2019 and frame.Date.iloc[-1].year > 2022)
    detail, selected, latest = run_sessions(frame, models=(model_name,), relative=relative, include_pending=True,
                                           volatility_heads=volatility_heads)
    rows = []
    for step, history in detail.dropna(subset=["Actual_price"]).groupby("Step", sort=True):
        actual = history.Actual_price
        error = history.Pred_price - actual
        rows.append(dict(Step=step, N=len(history), MAE=error.abs().mean(),
                         RMSE=np.sqrt(error.pow(2).mean()),
                         Baseline_RMSE=np.sqrt((history.Origin_close - actual).pow(2).mean()),
                         MAPE=100 * (error.abs() / actual).mean(),
                         R2=r2_score(actual, history.Pred_price),
                         Direction_pct=100 * np.sign(history.Pred_leg).eq(np.sign(history.Actual_leg)).mean()))
    return detail, pd.DataFrame(rows), latest, selected.iloc[0], relative


def next_time_point(last_date, interval, ticker):
    if ticker not in US_TICKERS:
        return None
    cal = xcals.get_calendar("XNYS")
    stamp = pd.Timestamp(last_date)
    day = pd.Timestamp(stamp.date())
    if day < cal.first_session or day >= cal.last_session:
        return None
    if interval == "1d":
        local_day = stamp.date()
        return cal.date_to_session(pd.Timestamp(local_day) + pd.Timedelta(days=1), direction="next")
    local = stamp.tz_convert(cal.tz) if stamp.tzinfo else stamp.tz_localize(cal.tz)
    session = pd.Timestamp(local.date())
    candidate = local + pd.Timedelta(interval.replace("m", "min"))
    if cal.is_session(session) and candidate < cal.session_close(session):
        return candidate.tz_convert(stamp.tzinfo) if stamp.tzinfo else candidate.tz_localize(None)
    following = cal.date_to_session(session + pd.Timedelta(days=1), direction="next")
    opening = cal.session_open(following)
    return opening.tz_convert(stamp.tzinfo) if stamp.tzinfo else opening.tz_convert(cal.tz).tz_localize(None)


def make_realtime_price_chart(df, ticker, interval):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df["Date"],
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="OHLC",
        increasing_line_color="#16a34a",
        decreasing_line_color="#dc2626",
    ))
    fig.add_trace(go.Scatter(x=df["Date"], y=df["SMA_30"], name="SMA30", mode="lines", line=dict(width=1.5)))
    fig.add_trace(go.Scatter(x=df["Date"], y=df["SMA_90"], name="SMA90", mode="lines", line=dict(width=1.5)))
    fig.update_layout(
        title=f"Giá thực tế cập nhật theo thời gian - {ticker} ({interval})",
        template="plotly_white",
        height=560,
        xaxis_rangeslider_visible=False,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def make_prediction_chart(df, backtest, latest_info, ticker, interval):
    next_date = next_time_point(latest_info["last_date"], interval, ticker)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Date"],
        y=df["Close"],
        name="Giá thực tế",
        mode="lines",
        line=dict(width=2),
    ))
    fig.add_trace(go.Scatter(
        x=backtest["Date"],
        y=backtest["Predicted_Close_Next"],
        name="Dự đoán trong tập kiểm tra",
        mode="lines",
        line=dict(width=2, dash="dot"),
    ))
    if next_date is not None:
        fig.add_trace(go.Scatter(
            x=[latest_info["last_date"], next_date],
            y=[latest_info["last_close"], latest_info["next_close"]],
            name="Dự đoán điểm kế tiếp",
            mode="lines+markers",
            line=dict(width=4),
            marker=dict(size=10),
        ))
    fig.update_layout(
        title=f"Dự đoán giá kế tiếp - {ticker}",
        template="plotly_white",
        height=520,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


MODEL_COLORS = {"LSTM": "#007568", "TFT": "#ad461e", "Linear Regression": "#4766ab",
                "Random Forest": "#8247a0", "XGBoost": "#a67604", BASELINE: "#737b85",
                BEFORE_THRESHOLD: "#758498", AFTER_THRESHOLD: "#007568"}


def direction(values):
    return pd.Series(np.sign(values), index=values.index).map({1: "Tăng", -1: "Giảm", 0: "Đi ngang"})


def observed_path(frame, origin, ticker):
    pos = frame.Date.searchsorted(origin)
    dates = frame.Date.iloc[pos + 1:pos + 1 + STEPS].tolist()
    prices = frame.Close.iloc[pos + 1:pos + 1 + STEPS].tolist()
    current = dates[-1] if dates else origin
    while len(dates) < STEPS:
        current = next_time_point(current, "1d", ticker) if current is not None else None
        dates.append(current)
        prices.append(np.nan)
    path = pd.DataFrame({"Step": range(1, STEPS + 1), "Target": dates, "Actual": prices})
    close = frame.Close.iloc[pos]
    path["Actual_direction"] = direction(path.Actual - path.Actual.shift(1, fill_value=close))
    return close, path


def compare_path(model, sessions, origin, truth):
    detail, _, latest, _, _ = sessions
    if origin == latest.Origin.iloc[0]:
        path = latest[["Step", "Pred_price", "Pred_return_pct"]]
    else:
        path = detail.loc[detail.Origin.eq(origin), ["Step", "Pred_price", "Pred_leg"]].copy()
        path["Pred_return_pct"] = 100 * np.expm1(path.pop("Pred_leg"))
    return score_session_path(model, path, truth)


def score_session_path(label, path, truth):
    rows = truth.merge(path, on="Step", validate="one_to_one")
    rows["Model"] = label
    rows["Pred_direction"] = direction(rows.Pred_return_pct)
    rows["Error"] = rows.Pred_price - rows.Actual
    rows["Error_pct"] = 100 * rows.Error / rows.Actual
    rows["Verdict"] = np.where(rows.Actual.isna(), "Chờ đóng cửa",
                               np.where(rows.Pred_direction.eq(rows.Actual_direction), "Đúng", "Sai"))
    return rows


def session_chart(ticker, primary, origin, close, comparison):
    truth = comparison.loc[comparison.Model.eq(primary)]
    ticks = ["Phiên gốc", *[f"Phiên +{i}" for i in truth.Step]]
    dates = [origin.strftime("%d/%m/%Y")] + [
        d.strftime("%d/%m/%Y") if pd.notna(d) else "" for d in truth.Target]
    chart = go.Figure()
    for model, rows in comparison.groupby("Model", sort=False):
        focus = model == primary
        labels = [f"{close:,.4f}"] + [
            f"{row.Pred_direction} {row.Pred_return_pct:+.4f}%<br>{row.Pred_price:,.4f}"
            for row in rows.itertuples()]
        checks = ["Giá gốc"] + [
            f"Lệch {r.Error:+,.4f} ({r.Error_pct:+.3f}%) · {r.Verdict} chiều"
            if pd.notna(r.Actual) else "Chờ giá thực tế" for r in rows.itertuples()]
        chart.add_trace(go.Scatter(
            name=model, x=[0, *rows.Step], y=[close, *rows.Pred_price],
            mode="lines+markers+text" if focus else "lines+markers",
            text=["", *labels[1:]], textposition="top center",
            line=dict(color=MODEL_COLORS[model], width=3 if focus else 1.7,
                      dash="solid" if model == AFTER_THRESHOLD else "dot"),
            marker=dict(size=10 if focus else 6,
                        symbol=["circle", *rows.Pred_direction.map(
                            {"Tăng": "triangle-up", "Giảm": "triangle-down", "Đi ngang": "diamond"})]),
            customdata=list(zip(dates, labels, checks)),
            hovertemplate="%{customdata[0]}<br>%{customdata[1]}<br>%{customdata[2]}<extra>%{fullData.name}</extra>"))
    known = truth.dropna(subset=["Actual"])
    actual = [close, *known.Actual]
    chart.add_trace(go.Scatter(
        name="Giá thực tế", x=[0, *known.Step], y=actual,
        mode="lines+markers+text", line=dict(color="#183652", width=3),
        marker=dict(symbol="circle", size=9), text=[f"{v:,.4f}" for v in actual],
        textposition="bottom center", customdata=["Giá gốc", *known.Actual_direction],
        hovertemplate="Thực tế %{y:,.4f} · %{customdata}<extra></extra>"))
    values = [*actual, *comparison.Pred_price]
    padding = max((max(values) - min(values)) * .36, abs(close) * .0001, 1e-8)
    chart.update_layout(title=f"{ticker} · Dự báo từ {dates[0]}", height=480,
                        margin=dict(l=28, r=28, t=60, b=45), template="plotly_white",
                        legend=dict(orientation="h", y=-.21), hovermode="x unified",
                        xaxis=dict(tickmode="array", tickvals=[0, *truth.Step], range=[-.43, 3.43],
                                   ticktext=[f"{t}<br>{d}" if d else t for t,d in zip(ticks, dates)]),
                        yaxis=dict(title="Giá đóng cửa", tickformat=",.4f",
                                   range=[min(values)-padding, max(values)+padding]))
    return chart


def single_session_chart(ticker, origin, rows):
    step = int(rows.Step.iloc[0])
    target = rows.Target.iloc[0]
    date = target.strftime("%d/%m/%Y") if pd.notna(target) else "Chưa có lịch sàn"
    prices = rows.Pred_price.tolist()
    labels = [f"{r.Pred_price:,.4f} · {r.Pred_direction}" for r in rows.itertuples()]
    checks = [f"Lệch {r.Error:+,.4f} ({r.Error_pct:+.3f}%) · {r.Verdict} chiều"
              if pd.notna(r.Actual) else "Chờ đóng cửa" for r in rows.itertuples()]
    fig = go.Figure(go.Scatter(
        name="Giá dự báo", x=rows.Model.tolist(), y=prices, mode="markers+text",
        text=labels, textposition="top center", customdata=checks,
        marker=dict(color=rows.Model.map(MODEL_COLORS).tolist(), size=12),
        hovertemplate="%{x}<br>%{text}<br>%{customdata}<extra></extra>"))
    real = rows.Actual.iloc[0]
    if pd.notna(real):
        fig.add_hline(y=real, line_color="#183652", line_dash="dash",
                      annotation_text=f"Thực tế {real:,.4f} · {rows.Actual_direction.iloc[0]}",
                      annotation_position="bottom right")
        prices.append(real)
    pad = max((max(prices) - min(prices)) * .45, abs(prices[0]) * .0001, 1e-8)
    fig.update_layout(title=f"{ticker} · Phiên +{step} ({date}) · dự báo từ {origin:%d/%m/%Y}",
                      template="plotly_white", height=410, showlegend=False,
                      margin=dict(t=65, l=20, r=28, b=45),
                      yaxis=dict(title="Giá đóng cửa", tickformat=",.4f",
                                 range=[min(prices) - pad, max(prices) + pad]))
    return fig


def show_session_comparison_table(comparison, label="Mô hình"):
    st.markdown("**Đối chiếu từng phiên**")
    st.caption("Lệch giá bằng giá dự báo trừ giá thực tế. Chiều ở +2 so với +1, chiều ở +3 so với +2.")
    columns = {"Step": "Phiên", "Target": "Ngày", "Model": label, "Actual": "Giá thực tế",
               "Pred_price": "Giá dự báo", "Error": "Lệch giá", "Error_pct": "Lệch (%)",
               "Actual_direction": "Chiều thực tế", "Pred_direction": "Chiều dự báo", "Verdict": "Đúng / sai"}
    table = comparison.sort_values("Step", kind="stable")[list(columns)].rename(columns=columns)
    table["Phiên"] = "+" + table["Phiên"].astype(str)
    table["Ngày"] = pd.to_datetime(table["Ngày"]).dt.strftime("%d/%m/%Y")
    formats = {c: st.column_config.NumberColumn(format="%.4f") for c in
               ["Giá thực tế", "Giá dự báo", "Lệch giá", "Lệch (%)"]}
    st.dataframe(table, column_config=formats, width="stretch", hide_index=True)


def show_tsla_threshold_comparison(frame, model):
    st.subheader(f"TSLA · {model} trước và sau hiệu chỉnh ngưỡng")
    st.caption("Dự báo test đã lưu từ notebook TSLA. Hai phiên bản dùng cùng một mô hình, "
               "với ngưỡng 0 hoặc ngưỡng chọn bằng balanced accuracy trên validation.")
    try:
        predictions = pd.read_csv(TSLA_RESULTS_DIR / "nguong_du_bao_test.csv", parse_dates=["Origin", "Target"])
        cutoffs = pd.read_csv(TSLA_RESULTS_DIR / "nguong_can_bang_validation.csv")
    except (OSError, ValueError) as exc:
        st.error(f"Không đọc được kết quả test TSLA. {exc}")
        return
    model_predictions = predictions.loc[predictions.Model.eq(model)]
    if model_predictions.empty:
        st.error(f"Chưa có dự báo test TSLA cho {model}.")
        return
    origins = model_predictions.Origin.drop_duplicates().sort_values(ascending=False).tolist()
    example = pd.Timestamp("2026-05-14")
    origin = st.selectbox("Phiên gốc · TSLA", origins, index=origins.index(example) if example in origins else 0,
                          format_func=lambda d: d.strftime("%d/%m/%Y"), key="tsla_threshold_origin")
    close, truth = observed_path(frame, origin, "TSLA")
    day = model_predictions.loc[model_predictions.Origin.eq(origin)].sort_values("Step")
    observed = truth.set_index("Step").loc[day.Step]
    if (not np.array_equal(observed.Target.to_numpy(), day.Target.to_numpy())
            or not np.allclose(observed.Actual, day.Actual_price)
            or not np.allclose(close, day.Origin_close)):
        st.error("Ngày giao dịch hoặc giá thực tế không khớp với bản TSLA dùng để kiểm thử.")
        return

    paths = []
    for stage, label in [("before", BEFORE_THRESHOLD), ("after", AFTER_THRESHOLD)]:
        path = day[["Step", f"Pred_price_{stage}"]].rename(columns={f"Pred_price_{stage}": "Pred_price"})
        path["Pred_return_pct"] = 100 * np.expm1(day[f"Pred_leg_{stage}"])
        paths.append(score_session_path(label, path, truth))
    comparison = pd.concat(paths, ignore_index=True)
    if len(day) < STEPS:
        st.caption(f"Có {len(day)}/{STEPS} phiên đã chốt giá trong bản dữ liệu đến {frame.Date.iloc[-1]:%d/%m/%Y}.")
    all_sessions = "Tất cả phiên có dữ liệu"
    horizon = st.radio("Phiên đối chiếu · TSLA", [all_sessions, *day.Step.tolist()],
                       format_func=lambda h: all_sessions if h == all_sessions else f"Phiên +{h}",
                       horizontal=True, key="tsla_threshold_horizon")
    if horizon == all_sessions:
        figure = session_chart("TSLA", AFTER_THRESHOLD, origin, close, comparison)
    else:
        comparison = comparison.loc[comparison.Step.eq(horizon)]
        figure = single_session_chart("TSLA", origin, comparison)
    st.plotly_chart(figure, width="stretch")
    show_session_comparison_table(comparison, label="Phiên bản")
    model_cutoffs = cutoffs.loc[cutoffs.Model.eq(model)].sort_values("Step")
    thresholds = "  ·  ".join(f"+{row.Step} {row.Threshold_bps:.2f}" for row in model_cutoffs.itertuples())
    st.caption(f"Ngưỡng {model} trên log-lợi suất dự báo, tính theo điểm cơ bản · {thresholds}.")


def show_three_sessions(ticker, model, frame, item):
    sessions = item["sessions"]
    detail, stats, _, selection, relative = sessions
    last = frame.iloc[-1]
    origins = detail.loc[detail.Step.eq(1), "Origin"].iloc[::-1].tolist()
    origin = st.selectbox(f"Phiên gốc · {ticker}", [last.Date, *origins],
                          format_func=lambda d: d.strftime("%d/%m/%Y"), key=f"origin_{ticker}")
    close, truth = observed_path(frame, origin, ticker)
    paths = [compare_path(model, sessions, origin, truth)]
    if origin != last.Date:
        peers = [m for m in MODELS if m != model]
        chosen = st.multiselect(f"So sánh thêm mô hình · {ticker}", peers, default=peers,
                                key=f"peers_{ticker}_{model}")
        with st.spinner(f"Đang đối chiếu dự báo từng phiên của {ticker}…"):
            for peer in chosen:
                try:
                    adjusted = item["adjusted"] and peer in ("LSTM", "TFT")
                    peer_sessions = forecast_three_sessions(frame, peer, adjusted)
                    paths.append(compare_path(peer, peer_sessions, origin, truth))
                except (ImportError, ValueError, RuntimeError) as exc:
                    st.error(f"{peer}: {exc}")
    comparison = pd.concat(paths, ignore_index=True)
    step_options = ["Cả 3 phiên", *[f"Phiên +{i}" for i in range(1, STEPS + 1)]]
    horizon = "Cả 3 phiên"
    if origin != last.Date:
        horizon = st.radio(f"Phiên đối chiếu · {ticker}", step_options, horizontal=True,
                           key=f"horizon_{ticker}")
    if horizon == "Cả 3 phiên":
        figure = session_chart(ticker, model, origin, close, comparison)
    else:
        comparison = comparison.loc[comparison.Step.eq(step_options.index(horizon))]
        figure = single_session_chart(ticker, origin, comparison)
    st.plotly_chart(figure, width="stretch")
    if truth.Actual.isna().any():
        st.caption("Các phiên chưa có giá đóng cửa trong nguồn dữ liệu được để trống khi chấm.")
    if truth.Target.isna().any():
        st.caption("Lịch sàn chưa xác định cho ngày tương lai. Trục ngang hiển thị thứ tự phiên.")
    if origin != last.Date:
        show_session_comparison_table(comparison)
    split = "65% / 15% / 20%" if relative else "mốc 2020 và 2022"
    epoch = f" · {int(selection.Best_epoch)} epoch" if model in ("LSTM", "TFT") else ""
    st.caption(f"{model} · Chia theo {split}{epoch} · Nhãn huấn luyện cuối {selection.Last_fit_target:%d/%m/%Y}.")
    with st.expander(f"Kết quả kiểm tra theo từng phiên · {ticker}"):
        st.dataframe(stats.rename(columns={"Step": "Phiên +", "N": "Số mẫu",
                     "Baseline_RMSE": "RMSE giữ nguyên giá", "Direction_pct": "Đúng chiều (%)",
                     "MAPE": "MAPE (%)"}).round(4), width="stretch", hide_index=True)
        st.dataframe(detail.sort_values(["Origin", "Step"]).tail(60), width="stretch", hide_index=True)


def make_rsi_macd_chart(df, ticker):
    fig_rsi = go.Figure()
    fig_rsi.add_trace(go.Scatter(x=df["Date"], y=df["RSI"], name="RSI", mode="lines"))
    fig_rsi.add_hline(y=70, line_dash="dash", annotation_text="Quá mua")
    fig_rsi.add_hline(y=30, line_dash="dash", annotation_text="Quá bán")
    fig_rsi.update_layout(title=f"RSI - {ticker}", template="plotly_white", height=330)

    fig_macd = go.Figure()
    fig_macd.add_trace(go.Bar(x=df["Date"], y=df["MACD"], name="MACD histogram"))
    fig_macd.add_trace(go.Scatter(x=df["Date"], y=df["MACD_Line"], name="MACD", mode="lines"))
    fig_macd.add_trace(go.Scatter(x=df["Date"], y=df["MACD_Signal"], name="Signal", mode="lines"))
    fig_macd.update_layout(title=f"MACD - {ticker}", template="plotly_white", height=330)
    return fig_rsi, fig_macd


def make_signal(latest_info, metrics):
    score = 0
    reasons = []

    if latest_info["next_return_pct"] > 1:
        score += 25
        reasons.append("dự đoán tăng khá tốt")
    elif latest_info["next_return_pct"] > 0:
        score += 12
        reasons.append("dự đoán tăng nhẹ")
    elif latest_info["next_return_pct"] < 0:
        score -= 15
        reasons.append("dự đoán giảm")
    else:
        reasons.append("dự đoán đi ngang")

    if metrics["MAPE"] < 3:
        score += 25
        reasons.append("MAPE thấp")
    elif metrics["MAPE"] < 6:
        score += 15
        reasons.append("MAPE ở mức chấp nhận")
    else:
        score -= 10
        reasons.append("MAPE còn cao")

    if latest_info["SMA_30"] > latest_info["SMA_90"]:
        score += 15
        reasons.append("SMA30 nằm trên SMA90")
    else:
        score -= 8
        reasons.append("SMA30 nằm dưới SMA90")

    if 40 <= latest_info["RSI"] <= 65:
        score += 12
        reasons.append("RSI trong vùng tương đối an toàn")
    elif latest_info["RSI"] > 70:
        score -= 15
        reasons.append("RSI quá mua")
    elif latest_info["RSI"] < 30:
        score -= 8
        reasons.append("RSI quá bán")

    if latest_info["Volatility_10"] < 0.025:
        score += 8
        reasons.append("biến động ngắn hạn thấp")
    else:
        score -= 5
        reasons.append("biến động ngắn hạn cao")

    if score >= 45:
        signal = "Đáng theo dõi"
    elif score >= 20:
        signal = "Theo dõi thêm"
    else:
        signal = "Cẩn trọng"

    return signal, score, reasons


def answer_chatbot(question, ranking_df):
    q = question.lower().strip()
    if ranking_df.empty:
        return "Bạn cần tải dữ liệu và chạy dự đoán trước, sau đó chatbot mới có thể tư vấn dựa trên kết quả mô hình."

    best = ranking_df.iloc[0]
    worst = ranking_df.iloc[-1]

    if "rủi ro" in q or "an toàn" in q:
        stable = ranking_df.sort_values(["Volatility_10", "MAPE"], ascending=[True, True]).iloc[0]
        return (
            f"Mã có vẻ ổn định hơn là **{stable['Ticker']}** vì biến động 10 phiên gần nhất thấp hơn và MAPE ở mức {stable['MAPE']:.2f}%. "
            f"Tuy nhiên đây chỉ là phân tích tham khảo, không phải khuyến nghị đầu tư."
        )

    if "tránh" in q or "không nên" in q or "cẩn trọng" in q:
        return (
            f"Mã cần cẩn trọng nhất trong nhóm hiện tại là **{worst['Ticker']}**. "
            f"Lý do: tín hiệu hiện tại là **{worst['Signal']}**, điểm tổng hợp {worst['Score']:.2f}, "
            f"dự đoán biến động {worst['Next_Return_%']:.2f}% và MAPE {worst['MAPE']:.2f}%."
        )

    if "so sánh" in q:
        top_rows = ranking_df.head(5)
        lines = ["So sánh nhanh các mã đang chọn:"]
        for _, row in top_rows.iterrows():
            lines.append(
                f"- **{row['Ticker']}**: dự đoán {row['Next_Return_%']:.2f}%, MAPE {row['MAPE']:.2f}%, tín hiệu {row['Signal']}, điểm {row['Score']:.2f}."
            )
        return "\n".join(lines)

    return (
        f"Dựa trên dữ liệu hiện tại, mã đáng theo dõi nhất là **{best['Ticker']}**.\n\n"
        f"Lý do chính:\n"
        f"- Giá mới nhất: **{best['Last_Close']:.2f}**\n"
        f"- Giá dự đoán kế tiếp: **{best['Next_Close']:.2f}**\n"
        f"- Biến động dự đoán: **{best['Next_Return_%']:.2f}%**\n"
        f"- MAPE: **{best['MAPE']:.2f}%**\n"
        f"- RSI: **{best['RSI']:.2f}**\n"
        f"- Tín hiệu: **{best['Signal']}**\n\n"
        f"Kết quả chỉ mang tính học tập và tham khảo, không phải lời khuyên đầu tư chắc chắn."
    )


# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.markdown("## ⚙️ Cấu hình")

mode = st.sidebar.radio("Chân trời dự báo", ["3 phiên giao dịch", "1 nến"], horizontal=True)
three_sessions = mode == "3 phiên giao dịch"
session_models = ["LSTM", "TFT", "Linear Regression", "Random Forest", "XGBoost", BASELINE]
model_name = st.sidebar.selectbox("Mô hình dự đoán", session_models if three_sessions else MODELS,
                                  index=0 if three_sessions else 2)
sources = ["Yahoo Finance tự động", "Tải CSV thủ công"]
if three_sessions:
    sources = ["SPY.csv của đồ án", TSLA_TEST_SOURCE, *sources]
data_source = st.sidebar.radio("Nguồn dữ liệu", sources)

if data_source == "Yahoo Finance tự động":
    ticker_text = st.sidebar.text_input("Nhập mã cổ phiếu", value="SPY" if three_sessions else "AAPL, MSFT, NVDA, TSLA, SPY")
    tickers = normalize_ticker_list(ticker_text)
    interval = "1d" if three_sessions else st.sidebar.selectbox("Tần suất dữ liệu", ["1d", "1h", "30m", "15m", "5m"])
    periods = ["1y", "2y", "5y"] if interval == "1d" else (["3mo", "6mo", "1y"] if interval == "1h" else ["1mo"])
    period = st.sidebar.selectbox("Khoảng dữ liệu", periods)
elif data_source == "Tải CSV thủ công":
    uploaded_files = st.sidebar.file_uploader(
        "Tải một hoặc nhiều file CSV",
        type=["csv"],
        accept_multiple_files=True,
        help="File cần có Date, Open, High, Low, Close, Volume.",
    )
    tickers = []
    period = "CSV"
    interval = "1d"
else:
    interval = "1d"

auto_refresh = data_source == "Yahoo Finance tự động" and st.sidebar.toggle("Bật tự động cập nhật", value=not three_sessions)
refresh_seconds = st.sidebar.slider("Tự cập nhật sau (giây)", min_value=15, max_value=300, value=60, step=15) if auto_refresh else 60

if auto_refresh:
    if st_autorefresh is not None:
        st_autorefresh(interval=refresh_seconds * 1000, key="auto_refresh_counter")
    else:
        st.sidebar.warning("Muốn tự cập nhật thật sự, hãy cài: py -m pip install streamlit-autorefresh")

if data_source == "Yahoo Finance tự động":
    st.sidebar.caption("Yahoo Finance có thể trả dữ liệu trễ tùy thị trường.")

# =====================================================
# LOAD DATA
# =====================================================
stock_data = {}
errors = []

if data_source == "Yahoo Finance tự động":
    if not tickers:
        st.warning("Vui lòng nhập ít nhất một mã cổ phiếu.")
        st.stop()

    with st.spinner("Đang tải dữ liệu mới nhất từ Yahoo Finance..."):
        for ticker in tickers:
            try:
                raw = download_yahoo_data(ticker, period, interval)
                feat = add_features(raw).dropna(subset=["Close"]).reset_index(drop=True)
                stock_data[ticker] = feat
            except Exception as e:
                errors.append(f"{ticker}: {e}")
elif data_source in ("SPY.csv của đồ án", TSLA_TEST_SOURCE):
    if data_source == "SPY.csv của đồ án":
        ticker, source_file = "SPY", Path(__file__).with_name("SPY.csv")
    else:
        ticker, source_file = "TSLA", TSLA_RESULTS_DIR / "TSLA_Yahoo_5y.csv"
    try:
        stock_data[ticker] = add_features(load_stock_csv(source_file))
    except (OSError, ValueError) as exc:
        errors.append(f"{ticker}: {exc}")
else:
    if not uploaded_files:
        st.info("Hãy tải file CSV ở sidebar để bắt đầu.")
        st.stop()

    for uf in uploaded_files:
        ticker = Path(uf.name).stem.upper().strip()
        try:
            clean = load_stock_csv(uf.getvalue(), ticker)
            feat = add_features(clean).dropna(subset=["Close"]).reset_index(drop=True)
            stock_data[ticker] = feat
        except Exception as e:
            errors.append(f"{ticker}: {e}")

if errors:
    for err in errors:
        st.error(err)

if not stock_data:
    st.stop()

selected_tickers = st.sidebar.multiselect(
    "Chọn mã hiển thị",
    list(stock_data.keys()),
    default=list(stock_data.keys())[: min(3, len(stock_data))],
)

if not selected_tickers:
    st.warning("Vui lòng chọn ít nhất một mã.")
    st.stop()

use_tsla_adjustment = False
if three_sessions and "TSLA" in selected_tickers:
    variants = ["Sau điều chỉnh", "Trước điều chỉnh"]
    if data_source == TSLA_TEST_SOURCE and model_name in ("LSTM", "TFT"):
        variants.insert(0, TSLA_THRESHOLD_VARIANT)
    variant = st.sidebar.radio("Pipeline LSTM/TFT cho TSLA", variants)
    if variant == TSLA_THRESHOLD_VARIANT:
        show_tsla_threshold_comparison(stock_data["TSLA"], model_name)
        st.stop()
    use_tsla_adjustment = variant == "Sau điều chỉnh"

last_update = datetime.now().strftime("%H:%M:%S %d/%m/%Y")
st.caption(f"Lần cập nhật dashboard: **{last_update}**")


# =====================================================
# TRAIN ALL SELECTED TICKERS
# =====================================================
results = {}
ranking_rows = []

with st.spinner(f"Đang chạy {model_name} cho {mode.lower()}…"):
    for ticker in selected_tickers:
        try:
            df = stock_data[ticker]
            if three_sessions:
                adjusted = use_tsla_adjustment and ticker == "TSLA"
                sessions = forecast_three_sessions(df, model_name, adjusted and model_name in ("LSTM", "TFT"))
                _, step_metrics, path, _, _ = sessions
                metrics = step_metrics.iloc[0].to_dict()
                first = path.iloc[0]
                last = df.iloc[-1]
                latest_info = dict(last_date=last.Date, last_close=last.Close,
                                   next_close=first.Pred_price, next_return_pct=first.Pred_return_pct,
                                   RSI=last.RSI, SMA_30=last.SMA_30, SMA_90=last.SMA_90,
                                   Volatility_10=last.Volatility_10)
                payload = {"sessions": sessions, "adjusted": adjusted}
            else:
                backtest, metrics, latest_info = train_and_predict_next(df, model_name)
                payload = {"backtest": backtest}
            signal, score, reasons = make_signal(latest_info, metrics)
            results[ticker] = {
                **payload,
                "metrics": metrics,
                "latest_info": latest_info,
                "signal": signal,
                "score": score,
                "reasons": reasons,
            }
            ranking_rows.append({
                "Ticker": ticker,
                "AsOf": latest_info["last_date"].isoformat(),
                "Last_Close": latest_info["last_close"],
                "Next_Close": latest_info["next_close"],
                "Next_Return_%": latest_info["next_return_pct"],
                "MAPE": metrics["MAPE"],
                "R2": metrics["R2"],
                "RSI": latest_info["RSI"],
                "Volatility_10": latest_info["Volatility_10"],
                "Signal": signal,
                "Score": score,
                "Reasons": ", ".join(reasons),
            })
        except Exception as e:
            st.error(f"{ticker}: {e}")

ranking_df = pd.DataFrame(ranking_rows).sort_values("Score", ascending=False) if ranking_rows else pd.DataFrame()

if ranking_df.empty:
    st.stop()

if three_sessions:
    tab_predict, tab_live, tab_rank, tab_chat = st.tabs(
        ["Dự báo 3 phiên", "Giá thực tế", "Xếp hạng phiên +1", "Chatbot"])
else:
    tab_live, tab_predict, tab_rank, tab_chat = st.tabs(
        ["Giá thực tế", "Dự báo nến kế tiếp", "Xếp hạng mã", "Chatbot"])

if not three_sessions:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Nguồn dữ liệu", data_source)
    c2.metric("Số mã", len(results))
    c3.metric("Mô hình", model_name)
    c4.metric("Chu kỳ", interval)
    c5.metric("Cập nhật", f"{refresh_seconds}s" if auto_refresh else "Thủ công")

with tab_rank:
    asof_options = sorted(ranking_df.AsOf.unique(), reverse=True)
    asof = st.selectbox("Thời điểm dữ liệu dùng để xếp hạng", asof_options)
    ranking_df = ranking_df.loc[ranking_df.AsOf.eq(asof)].reset_index(drop=True)
    st.caption(("Điểm xếp hạng dùng dự báo phiên +1. " if three_sessions else "") + "Điểm tổng hợp theo quy tắc minh họa. Chỉ các mã cùng thời điểm dữ liệu được xếp cùng bảng.")

    best = ranking_df.iloc[0]
    signal_delta = f"{best['Next_Return_%']:.2f}%"
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🏆 Mã được hệ thống đánh giá đáng theo dõi nhất")
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Ticker", best["Ticker"])
    b2.metric("Giá mới nhất", f"{best['Last_Close']:.2f}")
    b3.metric("Dự báo phiên +1" if three_sessions else "Dự đoán kế tiếp", f"{best['Next_Close']:.2f}", delta=signal_delta)
    b4.metric("Tín hiệu", best["Signal"])
    st.markdown("</div>", unsafe_allow_html=True)

with tab_live:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("📡 Biểu đồ giá thực tế cập nhật liên tục")
    st.caption(f"Chu kỳ nến: {interval}")
    st.markdown("</div>", unsafe_allow_html=True)

    for ticker in results:
        df = stock_data[ticker]
        info = results[ticker]["latest_info"]
        latest_change = df["Close"].pct_change().iloc[-1] * 100

        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader(f"{ticker}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Giá mới nhất", f"{info['last_close']:.2f}", delta=f"{latest_change:.2f}%")
        m2.metric("RSI", f"{info['RSI']:.2f}")
        m3.metric("SMA30", f"{info['SMA_30']:.2f}")
        m4.metric("SMA90", f"{info['SMA_90']:.2f}")
        st.plotly_chart(make_realtime_price_chart(df.tail(180), ticker, interval), width="stretch")

        rsi_fig, macd_fig = make_rsi_macd_chart(df.tail(180), ticker)
        c_rsi, c_macd = st.columns(2)
        c_rsi.plotly_chart(rsi_fig, width="stretch")
        c_macd.plotly_chart(macd_fig, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

if three_sessions:
    with tab_predict:
        st.subheader("Giá dự báo cho ba phiên giao dịch")
        st.write("Mỗi điểm cho biết giá đóng cửa dự báo và mức tăng hoặc giảm so với phiên liền trước. "
                 "Chọn phiên gốc trong lịch sử test để xem giá thực tế và đối chiếu từng mô hình.")
        for ticker, item in results.items():
            show_three_sessions(ticker, model_name, stock_data[ticker], item)
else:
    with tab_predict:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("🔮 Dự đoán giá kế tiếp")
        st.write("Mô hình được huấn luyện bằng dữ liệu lịch sử và dùng dòng dữ liệu mới nhất để dự đoán giá ở mốc tiếp theo.")
        st.markdown("</div>", unsafe_allow_html=True)

        for ticker in results:
            df = stock_data[ticker]
            item = results[ticker]
            info = item["latest_info"]
            metrics = item["metrics"]
            backtest = item["backtest"]
            next_date = next_time_point(info["last_date"], interval, ticker)

            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.subheader(f"{ticker} - Dự đoán kế tiếp")
            p1, p2, p3, p4, p5 = st.columns(5)
            p1.metric("Ngày/phiên mới nhất", pd.Timestamp(info["last_date"]).strftime("%Y-%m-%d %H:%M"))
            p2.metric("Mốc dự đoán", next_date.strftime("%Y-%m-%d %H:%M") if next_date is not None else "Phiên giao dịch kế tiếp")
            p3.metric("Giá hiện tại", f"{info['last_close']:.2f}")
            p4.metric("Giá dự đoán", f"{info['next_close']:.2f}", delta=f"{info['next_return_pct']:.2f}%")
            p5.metric("Tín hiệu", item["signal"])

            st.plotly_chart(make_prediction_chart(df.tail(250), backtest.tail(120), info, ticker, interval), width="stretch")

            mm1, mm2, mm3, mm4 = st.columns(4)
            mm1.metric("MAE", f"{metrics['MAE']:.4f}")
            mm2.metric("RMSE", f"{metrics['RMSE']:.4f}")
            mm3.metric("MAPE", f"{metrics['MAPE']:.2f}%")
            mm4.metric("R2", f"{metrics['R2']:.4f}")

            st.caption(f"Test {metrics['N']} phiên · chia {metrics['Split']} · đặc trưng {metrics['Features']} · "
                       f"RMSE giữ nguyên giá {metrics['Baseline_RMSE']:.4f} · "
                       f"R² lợi suất {metrics['R2_Return']:.4f} · đúng chiều {metrics['Direction_pct']:.2f}% · "
                       f"luôn đoán tăng {metrics['Always_up_pct']:.2f}%")
            with st.expander("Xem bảng backtest gần nhất"):
                show = backtest.tail(20).copy()
                show["Date"] = pd.to_datetime(show["Date"]).dt.strftime("%Y-%m-%d %H:%M")
                st.dataframe(show, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

with tab_rank:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("📊 Bảng xếp hạng cổ phiếu theo điểm tổng hợp")
    show_rank = ranking_df.copy()
    num_cols = ["Last_Close", "Next_Close", "Next_Return_%", "MAPE", "R2", "RSI", "Volatility_10", "Score"]
    for col in num_cols:
        show_rank[col] = show_rank[col].astype(float).round(4)
    st.dataframe(show_rank, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

    csv = ranking_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "⬇️ Tải bảng xếp hạng CSV",
        data=csv,
        file_name="stockvision_realtime_ranking.csv",
        mime="text/csv",
    )

with tab_chat:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🤖 Chatbot tư vấn dựa trên dữ liệu hiện tại")
    st.write("Bạn có thể hỏi: 'Mã nào đáng theo dõi nhất?', 'Mã nào rủi ro thấp?', 'So sánh các mã', 'Mã nào cần cẩn trọng?'")
    st.markdown("</div>", unsafe_allow_html=True)

    if "chat_history_realtime" not in st.session_state:
        st.session_state.chat_history_realtime = []

    for role, msg in st.session_state.chat_history_realtime:
        with st.chat_message(role):
            st.markdown(msg)

    question = st.chat_input("Nhập câu hỏi cho chatbot...")
    if question:
        st.session_state.chat_history_realtime.append(("user", question))
        answer = answer_chatbot(question, ranking_df)
        st.session_state.chat_history_realtime.append(("assistant", answer))
        st.rerun()

st.markdown(
    """
    <div class="note">
    ⚠️ Kết quả dự đoán chỉ phục vụ học tập, nghiên cứu và tham khảo. Mô hình không thể dự đoán chắc chắn thị trường vì giá cổ phiếu còn chịu ảnh hưởng bởi tin tức, kinh tế vĩ mô, lãi suất, tâm lý nhà đầu tư và nhiều yếu tố ngoài dữ liệu lịch sử.
    </div>
    """,
    unsafe_allow_html=True,
)
