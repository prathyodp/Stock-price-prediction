"""
Stock Prediction Dashboard (Streamlit + Plotly).

Run:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import fyers_client as fyc
from model import describe, run_backtest

HERE = Path(__file__).parent
DATA_CSV = HERE / "data" / "prices.csv"
SOURCE_TXT = HERE / "data" / "source.txt"

UP, DOWN, ACCENT = "#22c55e", "#ef4444", "#4f8cff"
MA20, MA50, MUTED = "#f5b544", "#c084fc", "#8a96b5"
PANEL = "#131a2e"

st.set_page_config(page_title="Stock Prediction Dashboard", page_icon="📈", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
.hero {padding: 6px 0 14px 0; border-bottom: 1px solid #23304f; margin-bottom: 18px;}
.hero h1 {margin: 0; font-size: 2rem; letter-spacing: .2px;
  background: linear-gradient(90deg, #4f8cff, #22c55e); -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;}
.hero p {margin: 4px 0 0 0; color: #8a96b5; font-size: .92rem;}
.kpi {background: linear-gradient(180deg, #18213a 0%, #131a2e 100%);
  border: 1px solid #23304f; border-radius: 14px; padding: 14px 16px;
  box-shadow: 0 4px 18px rgba(0,0,0,.25); height: 100%;}
.kpi .label {color: #8a96b5; font-size: .72rem; text-transform: uppercase; letter-spacing: .09em;}
.kpi .value {font-size: 1.55rem; font-weight: 700; margin-top: 4px; color: #e7ecf7;}
.kpi .sub {font-size: .8rem; margin-top: 2px; color: #8a96b5;}
.up {color: #22c55e !important;} .down {color: #ef4444 !important;}
.note {color: #8a96b5; font-size: .82rem; border-left: 3px solid #4f8cff;
  padding: 6px 12px; margin: 8px 0 14px 0; background: rgba(79,140,255,.06); border-radius: 6px;}
</style>
""", unsafe_allow_html=True)


# ---------- data loading (cached) ----------
@st.cache_data(show_spinner="Loading prices…")
def load_prices():
    df = pd.read_csv(DATA_CSV, parse_dates=["date"])
    source = SOURCE_TXT.read_text().strip() if SOURCE_TXT.exists() else "unknown"
    return df.sort_values(["ticker", "date"]).reset_index(drop=True), source


@st.cache_data(show_spinner="Training model and backtesting…")
def backtest(ticker: str, g: pd.DataFrame):
    return run_backtest(ticker, g)


def style(fig, height=420):
    fig.update_layout(
        template="plotly_dark", height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=64, b=10), hovermode="x unified",
        legend=dict(orientation="h", y=1.0, x=0, yanchor="bottom", bgcolor="rgba(0,0,0,0)"),
        font=dict(family="Inter, Segoe UI, Roboto, sans-serif", color="#e7ecf7"),
    )
    if fig.layout.title.text:
        fig.update_layout(title=dict(text=fig.layout.title.text, x=0, xanchor="left",
                                     y=0.97, yanchor="top", font=dict(size=15)))
    fig.update_xaxes(showgrid=False, linecolor="#23304f")
    fig.update_yaxes(gridcolor="#1e2945", zerolinecolor="#23304f")
    return fig


def kpi(label, value, sub="", tone=""):
    return (f'<div class="kpi"><div class="label">{label}</div>'
            f'<div class="value">{value}</div><div class="sub {tone}">{sub}</div></div>')


def pct(x):
    return f"{x:+.2f}%"


def tone(x):
    return "up" if x >= 0 else "down"


@st.fragment(run_every=10)
def live_panel(symbol: str, currency: str):
    """Live FYERS quote, refreshed every 10 seconds while the page is open."""
    try:
        q = fyc.fetch_quotes(fyc.fyers_model(), [symbol])[symbol]
    except Exception as exc:  # no token, expired token, network, or bad symbol
        st.info(f"Live quotes are off: {exc}")
        return
    status = "Market open" if fyc.is_market_open() else "Market closed (NSE 09:15–15:30 IST, Mon–Fri)"
    chg = q["change_pct"] or 0.0
    cols = st.columns(3)
    cols[0].markdown(kpi(f"{symbol} live", f"{currency}{q['ltp']:,.2f}",
                         f"{status} · {q['as_of']:%H:%M:%S} IST", tone(chg)),
                     unsafe_allow_html=True)
    cols[1].markdown(kpi("Change today", pct(chg), f"{currency}{(q['change'] or 0):+,.2f} vs. prev. close",
                         tone(chg)), unsafe_allow_html=True)
    cols[2].markdown(kpi("Day range", f"{currency}{q['low']:,.2f} – {currency}{q['high']:,.2f}",
                         f"volume {q['volume']:,}" if q["volume"] else ""),
                     unsafe_allow_html=True)


# ---------- load ----------
df, source = load_prices()
tickers = sorted(df["ticker"].unique())
is_demo = source.upper().startswith("DEMO")
data_min, data_max = df["date"].min(), df["date"].max()

with st.sidebar:
    st.markdown("## 📈 Controls")
    ticker = st.selectbox("Stock", tickers, index=0)
    preset = st.radio("Time range", ["1Y", "3Y", "All"], index=2, horizontal=True)
    show_ma = st.checkbox("Show moving averages (20 / 50-day)", value=True)
    st.divider()
    st.caption(f"Data: {data_min:%d %b %Y} → {data_max:%d %b %Y}")
    st.caption(f"Source: {'DEMO (synthetic)' if is_demo else source}")

years = {"1Y": 1, "3Y": 3}.get(preset)
start = data_min if years is None else max(data_min, data_max - pd.DateOffset(years=years))
end = data_max

st.markdown(
    '<div class="hero"><h1>Stock Prediction Dashboard</h1>'
    f'<p>Daily prices {data_min:%b %Y} → {data_max:%b %d, %Y} · '
    'machine-learning next-session forecast vs. a naive baseline · research use only</p></div>',
    unsafe_allow_html=True,
)

if is_demo:
    st.warning(
        "**Demo data.** These are synthetic random-walk prices, not real market prices. "
        "Run `python fetch_data.py --fyers` (NSE, needs FYERS login) or `python fetch_data.py` "
        "(Yahoo Finance) to replace it with real prices."
    )

# ---------- per-ticker data ----------
g = df[df["ticker"] == ticker].copy()
CUR = "₹" if ":" in ticker else "$"  # FYERS symbols (e.g. NSE:TCS-EQ) are INR; the rest are USD
if ":" in ticker:
    live_panel(ticker, CUR)
desc = describe(g)
gv = g[(g["date"] >= start) & (g["date"] <= end)].copy()
gv["ma20"] = g["close"].rolling(20).mean().loc[gv.index]
gv["ma50"] = g["close"].rolling(50).mean().loc[gv.index]
res = backtest(ticker, g)
m, fc = res.metrics, res.forecast

tab_price, tab_pred, tab_cmp, tab_data = st.tabs(
    ["📈 Price & risk", "🔮 Prediction & backtest", "⚖️ Compare stocks", "🗂 Data"]
)

# ---------- KPI row ----------
cols = st.columns(6)
cols[0].markdown(kpi(f"{ticker} close", f"{CUR}{desc['last_close']:,.2f}",
                     f"as of {desc['last_date']:%d %b %Y}"), unsafe_allow_html=True)
cols[1].markdown(kpi("Year to date", pct(desc["ytd_pct"]), "vs. last year-end close",
                     tone(desc["ytd_pct"])), unsafe_allow_html=True)
cols[2].markdown(kpi("1-year return", pct(desc["ret_1y_pct"]), "vs. close 12 months ago",
                     tone(desc["ret_1y_pct"])), unsafe_allow_html=True)
cols[3].markdown(kpi("Volatility", f"{desc['ann_vol_pct']:.1f}%", "annualised, daily returns"),
                 unsafe_allow_html=True)
cols[4].markdown(kpi("Max drawdown", pct(desc["max_dd_pct"]), "worst peak-to-trough, 2020–now",
                     "down"), unsafe_allow_html=True)
cols[5].markdown(kpi(f"Next session ({fc['date']:%d %b})", f"{CUR}{fc['price']:,.2f}",
                     f"model forecast · {pct(fc['change_pct'])}", tone(fc["change_pct"])),
                 unsafe_allow_html=True)

# ---------- Tab 1: price & risk ----------
with tab_price:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.72, 0.28])
    fig.add_trace(go.Candlestick(
        x=gv["date"], open=gv["open"], high=gv["high"], low=gv["low"], close=gv["close"],
        name="Price", increasing_line_color=UP, decreasing_line_color=DOWN,
        increasing_fillcolor=UP, decreasing_fillcolor=DOWN), row=1, col=1)
    if show_ma:
        fig.add_trace(go.Scatter(x=gv["date"], y=gv["ma20"], name="MA 20",
                                 line=dict(color=MA20, width=1.6)), row=1, col=1)
        fig.add_trace(go.Scatter(x=gv["date"], y=gv["ma50"], name="MA 50",
                                 line=dict(color=MA50, width=1.6)), row=1, col=1)
    vol_colors = np.where(gv["close"] >= gv["open"], UP, DOWN)
    fig.add_trace(go.Bar(x=gv["date"], y=gv["volume"], name="Volume",
                         marker_color=vol_colors, opacity=0.55), row=2, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False)
    fig.update_yaxes(title_text=f"Price ({CUR})", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    st.plotly_chart(style(fig, 560), use_container_width=True)

    c1, c2 = st.columns([1.1, 1])
    with c1:
        dd = desc["dd_series"]
        dd = dd[(dd.index >= start) & (dd.index <= end)]
        dfig = go.Figure(go.Scatter(x=dd.index, y=dd.values, fill="tozeroy", name="Drawdown",
                                    line=dict(color=DOWN, width=1.4),
                                    fillcolor="rgba(239,68,68,.25)"))
        dfig.update_layout(title="Drawdown from peak (%)")
        st.plotly_chart(style(dfig, 330), use_container_width=True)
    with c2:
        y = desc["yearly"]
        labels = [f"{int(r.year)}{' YTD' if r.partial else ''}" for r in y.itertuples()]
        ybar = go.Figure(go.Bar(
            x=labels, y=y["return_pct"], marker_color=[UP if v >= 0 else DOWN for v in y["return_pct"]],
            text=[f"{v:+.1f}%" for v in y["return_pct"]], textposition="outside", name="Return"))
        ybar.update_layout(title="Calendar-year return (%)", showlegend=False)
        st.plotly_chart(style(ybar, 330), use_container_width=True)

# ---------- Tab 2: prediction & backtest ----------
with tab_pred:
    st.markdown(
        '<div class="note">Model: gradient-boosted trees on 12 technical indicators (returns, moving-average '
        'ratios, volatility, RSI, volume change). Trained on the first 80% of dates and tested on the last 20%, '
        'which the model never saw. The baseline predicts "tomorrow = today". Research use only, not investment advice.</div>',
        unsafe_allow_html=True)

    mae_gain = (1 - m["mae_model"] / m["mae_naive"]) * 100
    rmse_gain = (1 - m["rmse_model"] / m["rmse_naive"]) * 100

    # Evaluation metric cards: split into two rows so values remain readable.
    a, b, c = st.columns(3)
    a.markdown(kpi("Model MAE (test)", f"{CUR}{m['mae_model']:,.2f}",
                   f"baseline {CUR}{m['mae_naive']:,.2f}", tone(mae_gain)), unsafe_allow_html=True)
    b.markdown(kpi("Model RMSE (test)", f"{CUR}{m['rmse_model']:,.2f}",
                   f"baseline {CUR}{m['rmse_naive']:,.2f}", tone(rmse_gain)), unsafe_allow_html=True)
    c.markdown(kpi("MAE vs. baseline", pct(mae_gain), "positive = model error is lower",
                   tone(mae_gain)), unsafe_allow_html=True)

    d, e, f = st.columns(3)
    d.markdown(kpi("Direction accuracy", f"{m['dir_acc']:.1f}%",
                   "coin flip ≈ 50%", tone(m["dir_acc"] - 50)), unsafe_allow_html=True)
    e.markdown(kpi("Strategy vs buy & hold", pct(m["strategy_return"]),
                   f"buy & hold {pct(m['buyhold_return'])} · before costs",
                   tone(m["strategy_return"] - m["buyhold_return"])), unsafe_allow_html=True)
    f.markdown(
    kpi(
        "Test observations",
        f"{m['n_test']:,}",
        f"{m['test_start']:%d %b %Y} – {m['test_end']:%d %b %Y}"
    ),
    unsafe_allow_html=True
)

    test = res.test
    pfig = go.Figure()
    pfig.add_trace(go.Scatter(x=test["next_date"], y=test["actual_next"], name="Actual next close",
                              line=dict(color="#e7ecf7", width=1.8)))
    pfig.add_trace(go.Scatter(x=test["next_date"], y=test["pred_close"], name="Model prediction",
                              line=dict(color=ACCENT, width=1.6)))
    pfig.add_trace(go.Scatter(x=test["next_date"], y=test["close"], name="Naive baseline (today's close)",
                              line=dict(color=MUTED, width=1.2, dash="dot")))
    pfig.update_layout(title=f"Test period: actual vs predicted next-session close ({m['test_start']:%b %Y} – {m['test_end']:%b %Y})")
    st.plotly_chart(style(pfig, 380), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        eq = go.Figure()
        eq.add_trace(go.Scatter(x=test["date"], y=(test["strategy_eq"] - 1) * 100, name="Model long/flat",
                                line=dict(color=ACCENT, width=1.8)))
        eq.add_trace(go.Scatter(x=test["date"], y=(test["buyhold_eq"] - 1) * 100, name="Buy & hold",
                                line=dict(color=MUTED, width=1.4, dash="dot")))
        eq.update_layout(title="Cumulative return on test period (%, before costs)")
        st.plotly_chart(style(eq, 340), use_container_width=True)
    with c2:
        err = pd.DataFrame({
            "Model error": test["pred_close"] - test["actual_next"],
            "Baseline error": test["close"] - test["actual_next"],
        })
        hist = px.histogram(err, barmode="overlay", nbins=70, opacity=0.6,
                            color_discrete_map={"Model error": ACCENT, "Baseline error": MUTED})
        hist.update_layout(title=f"Prediction error distribution ({CUR})", xaxis_title=f"error ({CUR})",
                           yaxis_title="days", legend_title_text="")
        st.plotly_chart(style(hist, 340), use_container_width=True)

    st.markdown(f"**Next-session forecast for {ticker}:** "
                f"{CUR}{fc['price']:,.2f} on {fc['date']:%A %d %b %Y} "
                f"({pct(fc['change_pct'])} vs. last close {CUR}{fc['last_close']:,.2f}). "
                "Model refit on all history before forecasting.")
    st.caption(f"Backtest rows: {m['n_test']:,} · Daily prices are close to a random walk, so a small edge over "
               "the baseline and a direction accuracy near 50% are normal. Strategy returns ignore trading costs.")

# ---------- Tab 3: compare ----------
with tab_cmp:
    chosen = st.multiselect("Stocks to compare", tickers, default=tickers)
    if not chosen:
        st.info("Pick at least one stock.")
    else:
        sub = df[df["ticker"].isin(chosen) & (df["date"] >= start) & (df["date"] <= end)]
        wide = sub.pivot(index="date", columns="ticker", values="close").sort_index()
        norm = wide.apply(lambda s: s / s.dropna().iloc[0] * 100)

        nfig = go.Figure()
        for t in chosen:
            nfig.add_trace(go.Scatter(x=norm.index, y=norm[t], name=t, line=dict(width=1.8)))
        nfig.update_layout(title="Growth of 100 (rebased to 100 at start of range)")
        st.plotly_chart(style(nfig, 400), use_container_width=True)

        c1, c2 = st.columns([1, 1])
        with c1:
            corr = wide.pct_change().corr()
            cfig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, aspect="auto",
                             color_continuous_scale=[[0, DOWN], [0.5, PANEL], [1, UP]],
                             title="Correlation of daily returns")
            st.plotly_chart(style(cfig, 380), use_container_width=True)
        with c2:
            rows = []
            for t in chosen:
                d_ = describe(df[df["ticker"] == t])
                rows.append({"Ticker": t, "Last close": round(d_["last_close"], 2),
                             "YTD %": round(d_["ytd_pct"], 2), "1Y %": round(d_["ret_1y_pct"], 2),
                             "Volatility %": round(d_["ann_vol_pct"], 2),
                             "Max drawdown %": round(d_["max_dd_pct"], 2)})
            st.markdown("**Summary (full history)**")
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

# ---------- Tab 4: data ----------
with tab_data:
    shown = gv[["date", "open", "high", "low", "close", "volume"]].sort_values("date", ascending=False)
    st.markdown(f"**{ticker}** · {len(shown):,} trading days in the selected range")
    num = ["open", "high", "low", "close"]
    shown_fmt = shown.copy()
    shown_fmt[num] = shown_fmt[num].round(2)
    st.dataframe(shown_fmt, hide_index=True,use_container_width=True, height=420)
    st.download_button("Download CSV", shown.to_csv(index=False).encode(),
                       file_name=f"{ticker}_prices.csv", mime="text/csv")
