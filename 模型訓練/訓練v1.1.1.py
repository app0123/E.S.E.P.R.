#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Taiwan Earthquake Multi-Model Training Data Generator
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from collections import defaultdict
from scipy.optimize import minimize_scalar
from scipy.stats import poisson
from scipy.spatial import cKDTree
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# 1. 原始資料解析
# ============================================================

def parse_gdms(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for r in data["body"]:
        try:
            ml = float(r[5]) if r[5] not in ("", None) else None
            if ml is None:
                continue
            dt_str = f"{r[0]} {r[1]}"
            try:
                dt = datetime.strptime(dt_str[:19], "%Y-%m-%d %H:%M:%S")
            except Exception:
                continue
            lat = float(r[2])
            lon = float(r[3])
            depth = float(r[4]) if r[4] not in ("", None) else np.nan
            rows.append({
                "datetime": dt,
                "lat": lat,
                "lon": lon,
                "depth": depth,
                "ML": ml,
                "source": "GDMS"
            })
        except Exception:
            continue
    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values("datetime").reset_index(drop=True)
    return df


def parse_cwa_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        infos = data["cwaopendata"]["Dataset"]["Catalog"]["EarthquakeInfo"]
    except (KeyError, TypeError, FileNotFoundError) as e:
        print(f"[warn] CWA JSON schema 不符或檔案缺失: {e}")
        return pd.DataFrame(columns=["datetime", "lat", "lon", "depth", "ML", "source"])
    rows = []
    for ei in infos:
        try:
            ot = ei["OriginTime"].replace("+08:00", "")
            dt = datetime.strptime(ot[:19], "%Y-%m-%dT%H:%M:%S")
            rows.append({
                "datetime": dt,
                "lat": float(ei["EpicenterLatitude"]),
                "lon": float(ei["EpicenterLongitude"]),
                "depth": float(ei["FocalDepth"]),
                "ML": float(ei["LocalMagnitude"]),
                "source": "CWA2026"
            })
        except Exception:
            continue
    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values("datetime").reset_index(drop=True)
    return df


def parse_event_list(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for e in data:
        try:
            dt = datetime.strptime(e["DateUTC"][:19], "%Y-%m-%dT%H:%M:%S")
            rows.append({
                "datetime": dt,
                "lat": float(e["Latitude"]),
                "lon": float(e["Longitude"]),
                "depth": float(e["Depth"]),
                "ML": float(e["ML"]),
                "hasPGA": bool(e.get("hasPGA", False)),
                "source": "PAlert_event_list"
            })
        except Exception:
            continue
    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values("datetime").reset_index(drop=True)
    return df


def parse_stations(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    stations = data["data"]["stationList"]["staInfos"]
    rows = []
    for s in stations:
        rows.append({
            "station": s["station"],
            "lat": float(s["lat"]),
            "lon": float(s["lon"]),
            "elev": float(s.get("elev", 0)),
            "area": s.get("area", ""),
            "start_at": s.get("start_at", "")
        })
    return pd.DataFrame(rows)


# ============================================================
# 2. 統計計算
# ============================================================

def maxc_mc(magnitudes, bin_width=0.1):
    mags = np.array(magnitudes)
    bins = np.arange(np.floor(mags.min()*10)/10,
                     np.ceil(mags.max()*10)/10 + bin_width, bin_width)
    hist, edges = np.histogram(mags, bins=bins)
    return edges[np.argmax(hist)]


def gft_mc(magnitudes, bin_width=0.1, confidence=0.95):
    mags = np.array(magnitudes)
    bins = np.arange(np.floor(mags.min()*10)/10,
                     np.ceil(mags.max()*10)/10 + bin_width, bin_width)
    best_mc = None
    best_r = -np.inf
    for i in range(len(bins) - 5):
        mc_cand = bins[i]
        above = mags[mags >= mc_cand]
        if len(above) < 50:
            continue
        b = 1.0 / (np.mean(above) - (mc_cand - bin_width/2.0)) / np.log(10)
        n = len(above)
        syn = mc_cand - bin_width/2 + np.random.exponential(1.0/(b*np.log(10)), n)
        hist_obs, _ = np.histogram(above, bins=bins[i:])
        hist_syn, _ = np.histogram(syn, bins=bins[i:])
        r = 100 - (np.sum(np.abs(hist_obs - hist_syn)) / (2.0 * n) * 100)
        if r > best_r:
            best_r = r
            best_mc = mc_cand
    return best_mc if best_mc is not None else maxc_mc(mags)


def mle_b_value(magnitudes, mc, bin_width=0.1):
    mags = np.array(magnitudes)
    mags = mags[mags >= mc]
    if len(mags) < 20:
        return np.nan, np.nan
    b = 1.0 / (np.mean(mags) - (mc - bin_width/2.0)) / np.log(10)
    n = len(mags)
    a = np.log10(n) + b * mc
    return a, b


def compute_annual_rates(df, mc, years_span):
    rates = {}
    for th in [4.0, 5.0, 6.0, 7.0]:
        n = ((df["ML"] >= th) & (df["ML"] >= mc)).sum()
        rates[f"M>={th}"] = float(n) / years_span
    return rates


# ============================================================
# 3. 多時間尺度標籤（雙指針向量化）
# ============================================================

TIME_WINDOWS = {
    "1w": 7, "1m": 30, "3m": 90, "6m": 180,
    "1y": 365, "3y": 365*3, "6y": 365*6, "9y": 365*9
}


def create_future_labels(df, windows=TIME_WINDOWS):
    df = df.sort_values("datetime").reset_index(drop=True)
    times = df["datetime"].values.astype("datetime64[ns]")
    mls = df["ML"].values
    n = len(df)

    for wname, days in windows.items():
        delta = np.timedelta64(days, "D")
        labels = {f"label_M{m}": np.zeros(n, dtype=np.int8) for m in [4, 5, 6, 7]}
        j = 0
        for i in range(n):
            t1 = times[i] + delta
            while j < n and times[j] <= t1:
                j += 1
            if j > i + 1:
                max_ml = mls[i+1:j].max()
                for m in [4, 5, 6, 7]:
                    if max_ml >= m:
                        labels[f"label_M{m}"][i] = 1
        for k, v in labels.items():
            df[f"{wname}_{k}"] = v
    return df


# ============================================================
# 4. 序列特徵（雙指針向量化）
# ============================================================

def add_sequence_features(df, lookbacks=[1, 3, 7, 14, 30]):
    df = df.sort_values("datetime").reset_index(drop=True)
    times = df["datetime"].values.astype("datetime64[ns]")
    mls = df["ML"].values
    n = len(df)
    energy = 10 ** (1.5 * mls)

    for lb in lookbacks:
        delta = np.timedelta64(lb, "D")
        cum_n = np.zeros(n, dtype=np.int32)
        cum_energy = np.zeros(n)
        max_ml = np.zeros(n)
        mean_ml = np.zeros(n)
        left = 0
        for i in range(n):
            t_start = times[i] - delta
            while left < i and times[left] < t_start:
                left += 1
            if i > left:
                past = mls[left:i]
                cum_n[i] = i - left
                cum_energy[i] = energy[left:i].sum()
                max_ml[i] = past.max()
                mean_ml[i] = past.mean()
        df[f"past{lb}d_n"] = cum_n
        df[f"past{lb}d_energy"] = cum_energy
        df[f"past{lb}d_maxML"] = max_ml
        df[f"past{lb}d_meanML"] = mean_ml
    return df


# ============================================================
# 5. 空間特徵（KDTree）
# ============================================================

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


def add_spatial_features(df, stations_df, k_nearest=5):
    if len(stations_df) == 0:
        df["sta_dist_mean_k5"] = 0.0
        df["sta_dist_min"] = 0.0
        return df
    sta_coords = stations_df[["lat", "lon"]].values
    tree = cKDTree(sta_coords)
    k = min(k_nearest, len(sta_coords))
    _, idxs = tree.query(df[["lat", "lon"]].values, k=k)
    if idxs.ndim == 1:
        idxs = idxs.reshape(-1, 1)

    sta_lat = stations_df["lat"].values
    sta_lon = stations_df["lon"].values
    ev_lat = df["lat"].values
    ev_lon = df["lon"].values

    dist_mean = np.zeros(len(df))
    dist_min = np.zeros(len(df))
    for i in range(len(df)):
        near = idxs[i]
        d = haversine(ev_lat[i], ev_lon[i], sta_lat[near], sta_lon[near])
        dist_mean[i] = d.mean()
        dist_min[i] = d.min()

    df["sta_dist_mean_k5"] = dist_mean
    df["sta_dist_min"] = dist_min
    return df


# ============================================================
# 6. 主程式
# ============================================================

def main():
    np.random.seed(42)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    cwa_dir = os.path.join(project_root, "資料獲取", "cwa")
    palert_dir = os.path.join(project_root, "資料獲取", "palert")
    out_dir = os.path.join(script_dir, "training_data")
    os.makedirs(out_dir, exist_ok=True)

    print("=== 1. 解析所有可用 catalog ===")
    gdms = parse_gdms(os.path.join(cwa_dir, "GDMScatalog.json"))
    cwa2026 = parse_cwa_json(os.path.join(cwa_dir, "E-A0073-001_本年度地震目錄.json"))
    eventlist = parse_event_list(os.path.join(palert_dir, "event_list.json"))
    stations = parse_stations(os.path.join(palert_dir, "各測站定位.txt"))

    all_eq = pd.concat([gdms, cwa2026, eventlist], ignore_index=True)
    all_eq = all_eq.drop_duplicates(subset=["datetime", "lat", "lon", "ML"], keep="first")
    all_eq = all_eq.sort_values("datetime").reset_index(drop=True)
    print(f"合併後總事件數: {len(all_eq)}")
    print(f"時間範圍: {all_eq['datetime'].min()} ~ {all_eq['datetime'].max()}")

    all_eq = all_eq[
        (all_eq["lat"] >= 20) & (all_eq["lat"] <= 27) &
        (all_eq["lon"] >= 118) & (all_eq["lon"] <= 124)
    ].copy()
    print(f"台灣區域事件數: {len(all_eq)}")

    print("\n=== 2. Mc 與 Gutenberg-Richter MLE ===")
    mc_maxc = maxc_mc(all_eq["ML"].values)
    mc_gft = gft_mc(all_eq["ML"].values)
    mc = max(mc_maxc, mc_gft)
    print(f"Mc (MAXC) = {mc_maxc:.2f}")
    print(f"Mc (GFT)  = {mc_gft:.2f}")
    print(f"採用 Mc   = {mc:.2f}")

    a_val, b_val = mle_b_value(all_eq["ML"].values, mc)
    print(f"MLE a = {a_val:.3f}, b = {b_val:.3f}")

    years_span = (all_eq["datetime"].max() - all_eq["datetime"].min()).days / 365.25
    rates = compute_annual_rates(all_eq, mc, years_span)
    print("年率:", rates)

    print("\n=== 3. 建立未來時間窗口標籤 ===")
    all_eq = create_future_labels(all_eq)

    print("\n=== 4. 序列特徵 ===")
    all_eq = add_sequence_features(all_eq)

    print("\n=== 5. 空間特徵（測站） ===")
    all_eq = add_spatial_features(all_eq, stations)

    print("\n=== 6. 輸出多模型訓練資料 ===")

    baseline_meta = {
        "Mc": float(mc),
        "a": float(a_val),
        "b": float(b_val),
        "years_span": float(years_span),
        "annual_rates": {k: float(v) for k, v in rates.items()},
        "n_events_above_Mc": int((all_eq["ML"] >= mc).sum()),
        "time_range": [str(all_eq["datetime"].min()), str(all_eq["datetime"].max())]
    }
    with open(os.path.join(out_dir, "01_baseline_GR_Poisson_meta.json"), "w") as f:
        json.dump(baseline_meta, f, indent=2, ensure_ascii=False)

    feature_cols = [c for c in all_eq.columns if c not in ["source"]]
    all_eq[feature_cols].to_parquet(
        os.path.join(out_dir, "02_full_events_features_labels.parquet"), index=False)
    all_eq[feature_cols].to_csv(
        os.path.join(out_dir, "02_full_events_features_labels.csv"), index=False)

    seq_cols = ["datetime", "lat", "lon", "depth", "ML"] + [
        c for c in all_eq.columns
        if c.startswith("past")
        or c.startswith("1w_") or c.startswith("1m_")
        or c.startswith("3m_") or c.startswith("6m_")
        or c.startswith("1y_") or c.startswith("3y_")
        or c.startswith("6y_") or c.startswith("9y_")
    ]
    all_eq[seq_cols].to_parquet(
        os.path.join(out_dir, "03_sequence_model_ready.parquet"), index=False)

    spa_cols = ["datetime", "lat", "lon", "depth", "ML",
                "sta_dist_mean_k5", "sta_dist_min"] + \
               [c for c in all_eq.columns if "label_M" in c]
    all_eq[spa_cols].to_parquet(
        os.path.join(out_dir, "04_spatial_model_ready.parquet"), index=False)

    etas_df = all_eq[["datetime", "lat", "lon", "depth", "ML"]].copy()
    etas_df["time_days"] = (
        etas_df["datetime"] - etas_df["datetime"].min()
    ).dt.total_seconds() / 86400.0
    etas_df.to_parquet(
        os.path.join(out_dir, "05_ETAS_point_process.parquet"), index=False)

    stations.to_csv(os.path.join(out_dir, "06_stations.csv"), index=False)

    config = {
        "random_seed": 42,
        "Mc": float(mc),
        "Mc_maxc": float(mc_maxc),
        "Mc_gft": float(mc_gft),
        "b_value": float(b_val),
        "a_value": float(a_val),
        "years_span": float(years_span),
        "n_events": int(len(all_eq)),
        "time_range": [str(all_eq["datetime"].min()), str(all_eq["datetime"].max())],
        "time_windows": TIME_WINDOWS,
        "magnitude_thresholds": [4, 5, 6, 7],
        "lookbacks": [1, 3, 7, 14, 30]
    }
    with open(os.path.join(out_dir, "00_config.json"), "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    model_list = {
        "models_supported": [
            "01_Baseline_GR_Poisson",
            "02_ETAS_spatiotemporal",
            "03_LSTM_sequence",
            "04_Spatial_Kernel",
            "05_Ensemble_BMA"
        ],
        "time_windows": list(TIME_WINDOWS.keys()),
        "magnitude_thresholds": [4, 5, 6, 7]
    }
    with open(os.path.join(out_dir, "00_model_list_and_notes.json"), "w") as f:
        json.dump(model_list, f, indent=2, ensure_ascii=False)

    print(f"\n完成！所有訓練資料已寫入: {out_dir}")
    for f in sorted(os.listdir(out_dir)):
        print("  -", f)


if __name__ == "__main__":
    main()