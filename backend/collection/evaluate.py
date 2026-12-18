"""Offline rail forecast audit. Run from the checkout with python -m backend.collection.evaluate."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from backend.config import load_config
from backend.aim.hoop import HoopFollow

BASE = Path("output/vision/yaw")
CAL = [BASE / f"pid-gp0-20261216-{s}.csv" for s in ("192633-384302", "193544-237331")]
TEST = [BASE / "pid-gp0-20261216-193608-899864.csv"]
GAP = .075  # largest allowed time between tags bracketing the future observation


def radius(errors):
    # 1-based ceil(.9*(n+1)), without floating-point rounding.
    values = np.sort(np.asarray(errors, float))
    rank = (9*(len(values)+1)+9)//10
    if rank > len(values) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Need at least nine finite, nonnegative calibration errors")
    return float(values[rank-1]), rank


def read_tags(path, forward):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    samples = [(float(r["time_s"]), -forward*math.tan(math.radians(float(r["hoop_deg"]))))
               for r in rows if r["hoop_source"] == "tag" and r["hoop_deg"]]
    if len(samples) < 2:
        raise ValueError(f"No usable tag series in {path}")
    ts, offset = np.array(samples).T
    if not np.isfinite(samples).all() or min(np.diff(ts)) <= 0 or max(abs(offset)) > .044:
        raise ValueError(f"Invalid timestamps or rail measurements in {path}")
    return ts-ts[0], offset, len(rows)


def predict(ts, offset, config, forward):
    # one new causal controller per run. No future tag values enter the fit.
    model = HoopFollow(config)
    forecast = np.full(len(ts), np.nan)
    for i, (t, y) in enumerate(zip(ts, offset)):
        state = {"rig": {"status": "tracked", "hoop_status": "tracked", "hoop_offset_m": float(y),
                         "T_base_rim": [[1,0,0,-forward],[0,1,0,float(y)],[0,0,1,.17],[0,0,0,1]]}}
        model.update(state, t)
        if model.arrival is not None:
            forecast[i] = -forward*math.tan(math.radians(model.arrival))
    return forecast


def score(ts, offset, forecast, horizon):
    target = ts + horizon
    j = np.searchsorted(ts, target)
    # use only short interpolation gaps. Never extrapolate beyond a recording.
    end = np.minimum(j, len(ts)-1)
    eligible = (j < len(ts)) & ((ts[end]-ts[end-1] <= GAP) | (ts[end] == target))
    measured = np.interp(target, ts, offset)
    keep = eligible & np.isfinite(forecast)
    return np.column_stack([ts, target, offset*1000, measured*1000, forecast*1000])[keep], int(eligible.sum())


def metrics(a, q):
    err = abs(a[:,3]-a[:,4])
    return dict(n=len(a), persistence_mae_mm=float(abs(a[:,3]-a[:,2]).mean()),
                model_mae_mm=float(err.mean()), coverage=float((err <= q).mean()),
                misses=int((err > q).sum()), width_mm=2*q)


def audit(cal, test, cfg, forward, out):
    out.mkdir(parents=True, exist_ok=True)
    if not 0 < cfg['horizon_s'] <= 1 or not 0 < forward < 1:
        raise ValueError("Check horizon and forward distance")
    info, seen = [], set()
    def replay(paths, role):
        parts = []
        for path in paths:
            ts, offset, total = read_tags(path, forward)
            digest = hashlib.sha256(np.column_stack([ts, offset]).tobytes()).hexdigest()
            if digest in seen:
                raise ValueError("Repeated run across inputs")
            seen.add(digest)
            forecast = predict(ts, offset, cfg, forward)
            a, eligible = score(ts, offset, forecast, cfg["horizon_s"])
            if not len(a):
                raise ValueError(f"No scorable forecasts in {path}")
            info.append(dict(file=path.name, role=role, samples_sha256=digest, rows=total,
                             direct_tags=len(ts), eligible=eligible, scored=len(a)))
            parts.append(a)
        return parts
    calibration = np.vstack(replay(cal, "calibration"))
    q, rank = radius(abs(calibration[:,3]-calibration[:,4]))
    trials = replay(test, "test")
    a = np.vstack(trials)
    report = dict(prediction=cfg, forward_m=forward, max_gap_s=GAP, runs=info,
                  calibration_n=len(calibration), rank=rank, radius_mm=q, test=metrics(a,q))
    with (out/"forecast.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow("run issue_s arrival_s baseline_mm measured_mm forecast_mm low_mm high_mm miss".split())
        for path, data in zip(test,trials):
            for row in data:
                w.writerow([path.name,*row,row[4]-q,row[4]+q,int(abs(row[3]-row[4])>q)])
    (out/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    return trials[0], report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cal", nargs="+",type=Path,default=CAL)
    p.add_argument("--test",nargs="+",type=Path,default=TEST)
    p.add_argument("--out",type=Path,default=Path("output/forecast"))
    p.add_argument("--forward-m",type=float,default=.23)
    cfg=load_config("physical")["prediction"]
    p.add_argument("--horizon-s",type=float,default=cfg["horizon_s"])
    args=p.parse_args()
    cfg["horizon_s"]=args.horizon_s
    a, report=audit(args.cal,args.test,cfg,args.forward_m,args.out)
    print(json.dumps(report,indent=2))
    from .plot import plot
    t, y, _ = read_tags(args.test[0], args.forward_m)
    plot(a,report,args.out,t,y*1000)


if __name__=="__main__":
    main()
