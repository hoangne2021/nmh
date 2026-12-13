"""Run from project root with python -m training.train [uci.zip]."""

from pathlib import Path
import sys, hashlib, json, zipfile, urllib.request, joblib, sklearn
import pandas as pd
import numpy as np
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from app.features import FIELDS, STATIONS, COLUMNS, build, predict_all

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00501/PRSA2017_Data_20130301-20170228.zip"
SHA = "d1b9261c54132f04c374f762f1e5e512af19f95c95fd6bfa1e8ac7e927e3b0b8"
OUT = Path("artifacts")
NAMES = [
    "Random Forest",
    "Extra Trees",
    "HistGradientBoosting",
    "Voting",
    "Stacking",
    "Persistence",
    "Lag 1",
]


def read(path):
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA, "Check UCI ZIP"
    times = pd.date_range("2013-03-01", "2017-02-28 23:00", freq="h")
    arr = []
    with zipfile.ZipFile(path) as z:
        for s in STATIONS:
            d = pd.read_csv(z.open(next(n for n in z.namelist() if "_" + s + "_" in n)))
            assert (d.station == s).all()
            d.index = pd.to_datetime(d[["year", "month", "day", "hour"]])
            arr.append(
                d.reindex(times)[
                    "PM2.5 PM10 SO2 NO2 CO O3 TEMP PRES DEWP RAIN WSPM".split()
                ].values
            )
    return np.stack(arr, axis=1), times.to_pydatetime()


def fit(X, y, dates, end, meta_start):
    # Out-of-time holdout stacking. Base learners only see earlier labels for meta fitting.
    early = dates < np.datetime64(meta_start)
    train = dates < np.datetime64(end)
    tail = train & ~early
    kw = dict(
        n_estimators=48, max_depth=13, min_samples_leaf=24, random_state=42, n_jobs=5
    )
    base = [
        RandomForestRegressor(**kw, max_samples=0.52, max_features=0.55),
        ExtraTreesRegressor(**kw, max_features=0.75),
        HistGradientBoostingRegressor(
            max_iter=155,
            max_leaf_nodes=23,
            learning_rate=0.065,
            min_samples_leaf=65,
            early_stopping=False,
            random_state=42,
        ),
    ]
    residual = y - X[:, 0]
    Z = []
    for m in base:
        print("fit", end, type(m).__name__, flush=True)
        m.fit(X[early], residual[early])
        Z.append(m.predict(X[tail]))
        m.fit(X[train], residual[train])
        if hasattr(m, "n_jobs"):
            m.n_jobs = 1
    return dict(base=base, meta=Ridge(alpha=10).fit(np.column_stack(Z), residual[tail]))


def score(y, p):
    diff = y - p
    return dict(
        n=len(y),
        mae=round(float(abs(diff).mean()), 5),
        rmse=round(float(np.sqrt((diff**2).mean())), 5),
        r2=round(float(r2_score(y, p)), 6),
    )


def evaluate(m, x, y):
    p = np.column_stack([predict_all(m, x), x[:, 0], x[:, COLUMNS.index("lag_1")]])
    return {key: score(y, p[:, j]) for j, key in enumerate(NAMES)}, p


def main():
    OUT.mkdir(exist_ok=True)
    a, t = read(Path(sys.argv[1] if len(sys.argv) > 1 else "uci.zip"))
    X = build(a[:-1], t[:-1])
    y = a[25:, :, 0]
    good = np.isfinite(X).all(2) & np.isfinite(y) & np.isfinite(a[24:-1, :, 0])
    dates = np.broadcast_to(np.array(t[25:], dtype="datetime64[h]")[:, None], y.shape)[
        good
    ]
    stations = np.nonzero(good)[1]
    X, y = X[good], y[good]
    valid = (dates >= np.datetime64("2016-01-01")) & (
        dates < np.datetime64("2016-09-01")
    )
    test = dates >= np.datetime64("2016-09-01")
    info = dict(
        version="da3-v1",
        source=URL,
        sha256=SHA,
        sklearn=sklearn.__version__,
        stations=STATIONS,
        features=len(COLUMNS),
        rows=int(a.shape[0] * 12),
        missing_pm25=int(np.isnan(a[:, :, 0]).sum()),
        counts=[int(q.sum()) for q in (~(valid | test), valid, test)],
        horizon=1,
        lookback=24,
        ranges=[
            "2013-03-01 … 2015-12-31",
            "2016-01-01 … 2016-08-31",
            "2016-09-01 … 2017-02-28",
        ],
    )
    print(info, flush=True)
    m = fit(X, y, dates, "2016-01-01", "2015-07-01")
    info["validation"], _ = evaluate(m, X[valid], y[valid])
    best = min(NAMES[:5], key=lambda n: info["validation"][n]["rmse"])
    print(info["validation"], best, flush=True)
    m = fit(X, y, dates, "2016-09-01", "2016-03-01")
    m["index"] = NAMES.index(best)
    m["columns"] = COLUMNS
    info["selected"] = best
    info["stacking_weights"] = m["meta"].coef_.tolist()
    info["test"], p = evaluate(m, X[test], y[test])
    info["by_station"] = {
        s: {
            n: score(y[test][stations[test] == i], p[stations[test] == i, j])
            for j, n in enumerate(NAMES)
        }
        for i, s in enumerate(STATIONS)
    }
    info["importance"] = dict(
        sorted(zip(COLUMNS, m["base"][0].feature_importances_), key=lambda v: -v[1])[
            :10
        ]
    )
    print(info["test"], flush=True)
    joblib.dump(m, OUT / "model.joblib", compress=3)
    info["model_sha256"] = hashlib.sha256(
        (OUT / "model.joblib").read_bytes()
    ).hexdigest()
    (OUT / "metrics.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    (OUT / "feature_columns.json").write_text(json.dumps(COLUMNS, indent=2))
    # Historical sample for offline fallback, with predictions on held-out timestamps.
    start = next(i for i, d in enumerate(t) if str(d) == "2017-02-10 00:00:00")
    days = []
    for k in range(start, start + 192):
        values = a[k].astype(object)
        values[~np.isfinite(a[k])] = None
        days.append([t[k].isoformat() + "+08:00", values.tolist()])
    (OUT / "sample.json").write_text(json.dumps(days, separators=(",", ":")))


if __name__ == "__main__":
    main()
