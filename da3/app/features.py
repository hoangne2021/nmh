"""Single feature contract shared by the batch trainer and FastAPI."""

import numpy as np

STATIONS = "Aotizhongxin Changping Dingling Dongsi Guanyuan Gucheng Huairou Nongzhanguan Shunyi Tiantan Wanliu Wanshouxigong".split()
FIELDS = (
    "pm25 pm10 so2 no2 co o3 temperature pressure dew_point rain wind_speed".split()
)
LAGS = [1, 2, 3, 6, 12, 24]
WINDOWS = [3, 6, 12, 24]
COLUMNS = (
    FIELDS
    + ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"]
    + [f"lag_{l}" for l in LAGS]
    + [f"{op}_{w}" for w in WINDOWS for op in ["mean", "std"]]
    + [
        "change_1",
        "change_3",
        "regional_gap",
        "regional_change",
        "pm10_gap",
        "o3_change",
        "no2_change",
        "co_change",
        "wind_change",
    ]
    + ["site_" + s for s in STATIONS]
)


def fill(a):
    # Carry observed inputs for up to 3 hours. Never fill labels.
    original = a
    a = a.copy()
    for k in (1, 2, 3):
        a[k:] = np.where(np.isfinite(a[k:]), a[k:], original[:-k])
    return a


def build(raw, times):
    """raw[T,12,11], sorted and hourly. Result[time after 24h,station,column]."""
    a = fill(raw)
    pm = a[:, :, 0]
    x = pm[24:]
    cols = list(a[24:].transpose(2, 0, 1))
    dates = times[24:]
    for phase, period in [
        ([d.hour for d in dates], 24),
        ([d.weekday() for d in dates], 7),
        ([d.month - 1 for d in dates], 12),
    ]:
        phi = np.array(phase)[:, None] * (2 * np.pi / period)
        cols.extend([np.broadcast_to(f(phi), x.shape) for f in (np.sin, np.cos)])
    cols.extend(pm[24 - l : -l] for l in LAGS)
    for w in WINDOWS:
        h = np.lib.stride_tricks.sliding_window_view(pm[:-1], w, axis=0)[24 - w :]
        cols.extend([h.mean(-1), h.std(-1, ddof=1)])
    region = np.nansum(pm, axis=1, keepdims=True) / np.maximum(
        1, np.isfinite(pm).sum(axis=1, keepdims=True)
    )
    cols.extend(
        [
            x - pm[23:-1],
            x - pm[21:-3],
            region[24:] - x,
            np.broadcast_to(region[24:] - region[23:-1], x.shape),
            a[24:, :, 1] - x,
        ]
    )
    cols.extend(a[24:, :, j] - a[23:-1, :, j] for j in (5, 3, 4, 10))
    cols.extend(np.broadcast_to(z, x.shape) for z in np.eye(len(STATIONS)))
    return np.stack(cols, axis=-1, dtype=np.float32)


def predict_all(models, X):
    delta = np.column_stack([model.predict(X) for model in models["base"]])
    variants = np.column_stack(
        [delta, delta @ np.array([0.4, 0.35, 0.25]), models["meta"].predict(delta)]
    )
    return np.maximum(0, X[:, 0, None] + variants)
