"""
Small ML extension: regime classification as an *auxiliary* problem.

Question: can a simple classifier of market regimes improve a base trend overlay?
Not "predict tomorrow's return with Random Forest".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


def make_features(prices: pd.Series, volume: pd.Series | None = None) -> pd.DataFrame:
    rets = prices.pct_change()
    feats = pd.DataFrame(index=prices.index)
    feats["vol_20"] = rets.rolling(20).std() * np.sqrt(252)
    feats["vol_60"] = rets.rolling(60).std() * np.sqrt(252)
    feats["momentum_60"] = prices / prices.shift(60) - 1.0
    ma200 = prices.rolling(200).mean()
    feats["ma_distance"] = prices / ma200 - 1.0
    if volume is not None:
        feats["volume_chg"] = volume.pct_change(20)
    else:
        feats["volume_chg"] = 0.0
    # rolling corr proxy vs own lag (weak autocorrelation proxy)
    feats["ret_autocorr"] = rets.rolling(60).corr(rets.shift(1))
    return feats


def label_good_trend_days(prices: pd.Series, forward: int = 20) -> pd.Series:
    """
    Crude label: next `forward` days realized return > 0 while above MA200.
    Used only for the auxiliary classification task.
    """
    above = prices > prices.rolling(200).mean()
    fwd = prices.shift(-forward) / prices - 1.0
    y = ((fwd > 0) & above).astype(float)
    y[~above] = 0.0
    return y


def walk_forward_classify(
    features: pd.DataFrame,
    labels: pd.Series,
    model: str = "logit",
    min_train: int = 504,
    step: int = 63,
) -> dict:
    """
    Expanding walk-forward. No random shuffle — that would leak future info.
    """
    df = features.join(labels.rename("y")).dropna()
    X_all = df.drop(columns=["y"])
    y_all = df["y"].astype(int)

    preds = pd.Series(index=df.index, dtype=float)
    proba = pd.Series(index=df.index, dtype=float)

    i = min_train
    while i < len(df) - 1:
        train_slice = slice(0, i)
        test_end = min(i + step, len(df))
        test_slice = slice(i, test_end)

        X_train = X_all.iloc[train_slice]
        y_train = y_all.iloc[train_slice]
        X_test = X_all.iloc[test_slice]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        if model == "rf":
            clf = RandomForestClassifier(
                n_estimators=100,
                max_depth=4,
                random_state=0,
                n_jobs=-1,
            )
        else:
            clf = LogisticRegression(max_iter=500, C=0.5)

        clf.fit(X_train_s, y_train)
        p = clf.predict_proba(X_test_s)[:, 1]
        yhat = (p >= 0.5).astype(float)
        proba.iloc[test_slice] = p
        preds.iloc[test_slice] = yhat
        i = test_end

    mask = preds.notna()
    y_true = y_all[mask]
    y_hat = preds[mask].astype(int)
    p_hat = proba[mask]

    out = {
        "preds": preds,
        "proba": proba,
        "accuracy": float(accuracy_score(y_true, y_hat)) if len(y_true) else np.nan,
        "auc": float(roc_auc_score(y_true, p_hat)) if y_true.nunique() > 1 else np.nan,
        "n_eval": int(mask.sum()),
    }
    return out
