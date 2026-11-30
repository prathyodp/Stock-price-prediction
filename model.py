"""
Features, chronological backtest and next-session forecast.

Model: gradient-boosted trees predicting the NEXT session's log return from technical indicators.
Evaluation: chronological 80/20 split. Rows are never shuffled, because shuffling leaks the future.
Baseline: "tomorrow's close = today's close" (naive). The model only adds value if it beats this.
"""
from dataclasses import dataclass, field
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES = ["ret1", "ret2", "ret3", "ret5", "ret10",
            "ma5_ratio", "ma20_ratio", "ma50_ratio",
            "vol10", "vol20", "rsi14", "volchg"]


def add_features(g: pd.DataFrame) -> pd.DataFrame:
    """Every feature at row t uses only information available at the close of day t."""
    g = g.sort_values("date").reset_index(drop=True).copy()
    c = g["close"]
    r = np.log(c).diff()
    g["ret1"] = r
    for k in (2, 3, 5, 10):
        g[f"ret{k}"] = np.log(c / c.shift(k))
    g["ma5_ratio"] = c / c.rolling(5).mean() - 1
    g["ma20_ratio"] = c / c.rolling(20).mean() - 1
    g["ma50_ratio"] = c / c.rolling(50).mean() - 1
    g["vol10"] = r.rolling(10).std()
    g["vol20"] = r.rolling(20).std()
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    g["rsi14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    g["volchg"] = np.log(g["volume"].replace(0, np.nan)).diff()
    g["target"] = np.log(c.shift(-1) / c)  # next session's log return (what we predict)
    return g


def make_model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.03, max_depth=3,
        min_samples_leaf=40, random_state=0,
    )


@dataclass
class Result:
    ticker: str
    features: pd.DataFrame            # full frame with indicators
    test: pd.DataFrame                # backtest rows: date, close, pred_close, actual_next, ...
    metrics: dict = field(default_factory=dict)
    forecast: dict = field(default_factory=dict)


def run_backtest(ticker: str, g: pd.DataFrame, train_frac: float = 0.8) -> Result:
    f = add_features(g)
    pool = f.dropna(subset=FEATURES + ["target"])
    cut = int(len(pool) * train_frac)
    train, test = pool.iloc[:cut], pool.iloc[cut:].copy()

    # ---- backtest on unseen dates ----
    model = make_model().fit(train[FEATURES], train["target"])
    pred_r = model.predict(test[FEATURES])
    test["pred_r"] = pred_r
    test["pred_close"] = test["close"] * np.exp(pred_r)              # predicted NEXT close
    test["actual_next"] = f["close"].shift(-1).loc[test.index]        # real NEXT close
    test["next_date"] = f["date"].shift(-1).loc[test.index]
    test = test.dropna(subset=["actual_next"])

    err_model = test["pred_close"] - test["actual_next"]
    err_naive = test["close"] - test["actual_next"]
    dir_hit = np.sign(test["pred_r"]) == np.sign(test["target"])

    # simple long/flat strategy: hold tomorrow's return only when the model predicts "up"
    # (before transaction costs, so it is an upper bound, not a trading recommendation)
    strat_r = np.where(test["pred_r"] > 0, test["target"], 0.0)
    strat_eq = np.exp(np.cumsum(strat_r))
    bh_eq = np.exp(np.cumsum(test["target"].values))
    test["strategy_eq"] = strat_eq
    test["buyhold_eq"] = bh_eq

    # ---- live forecast for the next session (refit on all history) ----
    model_all = make_model().fit(pool[FEATURES], pool["target"])
    last = f.dropna(subset=FEATURES).iloc[-1]
    fc_r = float(model_all.predict(pd.DataFrame([last[FEATURES].astype(float)]))[0])
    fc_price = float(last["close"] * math.exp(fc_r))
    fc_date = (last["date"] + pd.offsets.BDay(1))

    metrics = {
        "mae_model": float(err_model.abs().mean()),
        "mae_naive": float(err_naive.abs().mean()),
        "rmse_model": float(np.sqrt((err_model ** 2).mean())),
        "rmse_naive": float(np.sqrt((err_naive ** 2).mean())),
        "dir_acc": float(dir_hit.mean() * 100),
        "strategy_return": float((strat_eq[-1] - 1) * 100) if len(strat_eq) else 0.0,
        "buyhold_return": float((bh_eq[-1] - 1) * 100) if len(bh_eq) else 0.0,
        "test_start": test["date"].iloc[0],
        "test_end": test["date"].iloc[-1],
        "n_test": int(len(test)),
    }
    forecast = {
        "date": fc_date,
        "price": fc_price,
        "change_pct": (fc_price / float(f["close"].iloc[-1]) - 1) * 100,
        "last_close": float(f["close"].iloc[-1]),
        "last_date": f["date"].iloc[-1],
    }
    return Result(ticker, f, test, metrics, forecast)


def describe(g: pd.DataFrame) -> dict:
    """Descriptive stats for the overview cards (no model involved)."""
    g = g.sort_values("date")
    c = g.set_index("date")["close"]
    last_date = c.index[-1]
    ret = np.log(c).diff().dropna()
    dd = (c / c.cummax() - 1) * 100

    prev_year = c[c.index.year < last_date.year]
    ytd_base = prev_year.iloc[-1] if len(prev_year) else c.iloc[0]
    year_ago = c[c.index <= last_date - pd.DateOffset(years=1)]
    ret_1y = (c.iloc[-1] / year_ago.iloc[-1] - 1) * 100 if len(year_ago) else np.nan

    yr_last = c.groupby(c.index.year).last()
    yr_base = yr_last.shift(1)
    yr_base.iloc[0] = c[c.index.year == yr_last.index[0]].iloc[0]
    yearly = pd.DataFrame({
        "year": yr_last.index,
        "return_pct": ((yr_last / yr_base - 1) * 100).values,
        "partial": yr_last.index == last_date.year,
    })

    return {
        "last_close": float(c.iloc[-1]),
        "last_date": last_date,
        "ytd_pct": float((c.iloc[-1] / ytd_base - 1) * 100),
        "ret_1y_pct": float(ret_1y),
        "ann_vol_pct": float(ret.std() * math.sqrt(252) * 100),
        "max_dd_pct": float(dd.min()),
        "dd_series": dd,
        "yearly": yearly,
    }
