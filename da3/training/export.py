"""Prepare precomputed test replay and optional browser-native live inference."""

import json, sys, shutil
from pathlib import Path
from app.main import State, DIR, ROOT
from app.features import STATIONS, FIELDS
import numpy as np


def to_browser(m):
    def tree(t):
        return [
            (
                [
                    int(t.feature[i]),
                    float(t.threshold[i]),
                    int(t.children_left[i]),
                    int(t.children_right[i]),
                ]
                if t.children_left[i] != -1
                else float(t.value[i, 0, 0])
            )
            for i in range(t.node_count)
        ]

    rf, et, hgb = m["base"]

    def boost(p):
        return [
            (
                float(n["value"])
                if n["is_leaf"]
                else [
                    int(n["feature_idx"]),
                    float(n["num_threshold"]),
                    int(n["left"]),
                    int(n["right"]),
                ]
            )
            for n in p[0].nodes
        ]

    return {
        "forests": [[tree(e.tree_) for e in f.estimators_] for f in [rf, et]],
        "boost": [boost(p) for p in hgb._predictors],
        "bias": float(hgb._baseline_prediction[0, 0]),
        "coef": m["meta"].coef_.tolist(),
        "intercept": float(m["meta"].intercept_),
        "index": m["index"],
        "fields": FIELDS,
    }


def export():
    st = State()
    sample = json.loads((DIR / "sample.json").read_text())
    a = np.asarray([r[1] for r in sample], dtype=float)
    from app.features import build, predict_all
    from datetime import datetime

    X = build(a, [datetime.fromisoformat(r[0]) for r in sample])
    ok = np.isfinite(X).all(2) & np.isfinite(a[24:, :, 0])
    pred = np.full(ok.shape, np.nan)
    pred[ok] = predict_all(st.model, X[ok])[:, st.model["index"]]
    rows = [
        dict(
            time=d, values=v, pred=[round(y, 4) if np.isfinite(y) else None for y in p]
        )
        for (d, v), p in zip(sample[24:], pred)
    ]
    js = (
        "window.DATA="
        + json.dumps(
            dict(meta=st.meta, history=rows), separators=(",", ":"), allow_nan=False
        )
        + ";"
    )
    static = ROOT / "static"
    (static / "data.js").write_text(js)
    if len(sys.argv) > 1:
        dest = Path(sys.argv[1])
        dest.mkdir(exist_ok=True, parents=True)
        shutil.copytree(static, dest / "static", dirs_exist_ok=True)
        (dest / "index.html").write_text(
            (static / "index.html")
            .read_text()
            .replace(
                '<script src="/static/app.js">',
                '<script src="/static/live.js"></script><script src="/static/app.js">',
            )
        )
        (dest / "static/trees.json").write_text(
            json.dumps(to_browser(st.model), separators=(",", ":"))
        )
        shutil.copy(ROOT / "training/live.js", dest / "static/live.js")
        (dest / "static/index.html").unlink()


if __name__ == "__main__":
    export()
