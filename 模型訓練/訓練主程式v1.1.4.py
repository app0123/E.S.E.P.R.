import os
import sys
import json
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings("ignore")

import psutil
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss

try:
    import swanlab
    HAS_SWANLAB = True
except ImportError:
    HAS_SWANLAB = False
    swanlab = None

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "training_data")
OUT_DIR = os.path.join(SCRIPT_DIR, "model_outputs")
SWANLOG_DIR = os.path.join(OUT_DIR, "swanlog")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

TIME_WINDOWS = {
    "1w": 7, "1m": 30, "3m": 90, "6m": 180,
    "1y": 365, "3y": 365*3, "6y": 365*6, "9y": 365*9
}
MAG_THRESH = [4, 5, 6, 7]
SEQ_LEN = 30
EPOCHS = 15
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

class CMDDashboard:
    def __init__(self, max_logs=6):
        self.enabled = sys.stdout.isatty()
        self._ansi = self._setup_ansi()
        self.max_logs = max_logs
        self.logs = []
        self.state = {
            "phase": "初始化",
            "current_task": "-",
            "task_index": 0,
            "task_total": 0,
            "epoch": 0,
            "epoch_total": 0,
            "train_loss": None,
            "val_loss": None,
            "metrics": {},
        }
        self._has_rendered = False

    def _setup_ansi(self):
        if sys.platform == "win32":
            try:
                import ctypes
                kernel32 = ctypes.windll.kernel32
                # ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
                kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
                return True
            except Exception:
                return False
        return True

    def update(self, **kwargs):
        self.state.update(kwargs)

    def log(self, msg):
        self.logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
        if len(self.logs) > self.max_logs:
            self.logs = self.logs[-self.max_logs:]

    def render(self):
        if not self.enabled or not self._ansi:
            return
        frame = self._build_frame()
        if self._has_rendered:
            sys.stdout.write("\033[H\033[J")
        else:
            sys.stdout.write("\033[2J\033[H")
            self._has_rendered = True
        sys.stdout.write(frame)
        sys.stdout.flush()

    def _build_frame(self):
        lines = []
        lines.append("=" * 72)
        lines.append(
            f"  模型看板  |  "
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )
        lines.append("=" * 72)
        lines.append(f"  階段  : {self.state['phase']}")

        tt = self.state["task_total"]
        ti = self.state["task_index"]
        if tt > 0:
            bar = self._bar(ti, tt, 36)
            pct = (ti / tt) * 100
            lines.append(f"  任務  : {self.state['current_task']}")
            lines.append(f"          [{bar}] {pct:5.1f}%  ({ti}/{tt})")
        else:
            lines.append(f"  任務  : {self.state['current_task']}")

        et = self.state["epoch_total"]
        ee = self.state["epoch"]
        if et > 0:
            bar = self._bar(ee, et, 36)
            lines.append(f"  輪次  : [{bar}] {ee}/{et}")

        tl = self.state["train_loss"]
        vl = self.state["val_loss"]
        if tl is not None or vl is not None:
            s = "  損失  : "
            if tl is not None:
                s += f"train={tl:.5f}   "
            if vl is not None:
                s += f"val={vl:.5f}"
            lines.append(s)

        metrics = self.state["metrics"]
        if metrics:
            m_items = [f"{k}={v:.4f}" for k, v in list(metrics.items())[:6]]
            lines.append("  指標  : " + "  ".join(m_items))

        lines.append("-" * 72)
        try:
            vm = psutil.virtual_memory()
            cpu_avg = psutil.cpu_percent(percpu=False)
            cpu_cores = psutil.cpu_percent(percpu=True)
            cores_str = " ".join(f"{c:3.0f}%" for c in cpu_cores[:8])
            more = f" +{len(cpu_cores)-8}" if len(cpu_cores) > 8 else ""
            lines.append(f"  CPU   : 平均={cpu_avg:5.1f}%  核心=[{cores_str}{more}]")
            lines.append(
                f"  記憶體: {vm.percent:5.1f}%  "
                f"已用={vm.used/1e9:5.2f}GB / 總計={vm.total/1e9:5.2f}GB"
            )
            if torch.cuda.is_available():
                gpu_mem = torch.cuda.memory_allocated() / 1e9
                gpu_total = torch.cuda.get_device_properties(0).total_memory / 1e9
                gpu_name = torch.cuda.get_device_name(0)
                lines.append(f"  GPU   : {gpu_name}")
                lines.append(f"          顯存={gpu_mem:.2f}/{gpu_total:.2f}GB  裝置={DEVICE}")
            else:
                lines.append(f"  GPU   : CPU 模式  裝置={DEVICE}")
        except Exception as e:
            lines.append(f"  系統資源: 無法取得 ({e})")

        lines.append("-" * 72)
        if self.logs:
            for log_line in self.logs:
                lines.append(f"  {log_line}")
        else:
            lines.append("  (尚無日誌)")
        lines.append("=" * 72)
        return "\n".join(lines) + "\n"

    @staticmethod
    def _bar(cur, total, width=36):
        if total <= 0:
            return "-" * width
        filled = int(width * cur / total)
        return "#" * filled + "-" * (width - filled)


DASH = CMDDashboard()


def dash_log(msg):
    DASH.log(msg)
    DASH.render()


def resource_line():
    vm = psutil.virtual_memory()
    cpu = psutil.cpu_percent(percpu=True)
    cpu_str = " ".join(f"{c:3.0f}%" for c in cpu[:8])
    more = f"...+{len(cpu)-8}" if len(cpu) > 8 else ""
    return f"CPU[{cpu_str}{more}] 記憶體={vm.percent:.0f}%"


def log_system_scalars(step):
    if not HAS_SWANLAB or swanlab.get_run() is None:
        return
    data = {
        "system/cpu_avg": psutil.cpu_percent(percpu=False),
        "system/mem_percent": psutil.virtual_memory().percent,
    }
    percpu = psutil.cpu_percent(percpu=True)
    for i, p in enumerate(percpu[:8]):
        data[f"system/cpu_core_{i}"] = p
    swanlab.log(data, step=step)


def load_all_data():
    meta = json.load(open(os.path.join(DATA_DIR, "01_baseline_GR_Poisson_meta.json")))
    full = pd.read_parquet(os.path.join(DATA_DIR, "02_full_events_features_labels.parquet"))
    seq = pd.read_parquet(os.path.join(DATA_DIR, "03_sequence_model_ready.parquet"))
    spa = pd.read_parquet(os.path.join(DATA_DIR, "04_spatial_model_ready.parquet"))
    etas = pd.read_parquet(os.path.join(DATA_DIR, "05_ETAS_point_process.parquet"))
    stations = pd.read_csv(os.path.join(DATA_DIR, "06_stations.csv"))
    return meta, full, seq, spa, etas, stations


def _get_annual_rate(meta, mag_th):
    rates = meta.get("annual_rates", {})
    for key in (f"M>={mag_th}", f"M>={float(mag_th):.1f}", f"M>={int(mag_th)}.0"):
        if key in rates:
            return float(rates[key])
    return 0.0


def baseline_poisson_prob(meta, window_days, mag_th):
    annual_rate = _get_annual_rate(meta, mag_th)
    expected = annual_rate * (window_days / 365.25)
    return 1.0 - np.exp(-expected)


def run_baseline(meta):
    DASH.update(
        phase="Baseline 計算",
        current_task="Poisson 機率計算",
        task_index=0, task_total=1,
        epoch=0, epoch_total=0,
        train_loss=None, val_loss=None, metrics={},
    )
    DASH.render()

    results = {}
    for wname, days in TIME_WINDOWS.items():
        results[wname] = {}
        for m in MAG_THRESH:
            p = baseline_poisson_prob(meta, days, m)
            results[wname][f"M>={m}"] = float(p)

    if HAS_SWANLAB and swanlab.get_run() is not None:
        log_data = {}
        for wname in TIME_WINDOWS:
            for m in MAG_THRESH:
                log_data[f"baseline/{wname}/M{m}"] = results[wname][f"M>={m}"]
        swanlab.log(log_data, step=0)

    with open(os.path.join(OUT_DIR, "baseline_probs.json"), "w") as f:
        json.dump(results, f, indent=2)

    DASH.update(task_index=1)
    dash_log("Baseline 完成")
    return results


def etas_loglik_vec(params, times, mags, mc):
    mu, K, c, p, alpha = params
    if mu <= 0 or K <= 0 or c <= 0 or p <= 0.5 or p >= 2.5:
        return 1e10

    dt = times[:, None] - times[None, :]
    mask = dt > 0
    dt_pos = np.where(mask, dt, 1.0)

    trig_coef = K * np.exp(alpha * (mags - mc))
    denom = (dt_pos + c) ** p
    A = np.where(mask, trig_coef[None, :] / denom, 0.0)
    lam = mu + A.sum(axis=1)
    if np.any(lam <= 0):
        return 1e10

    ll = np.log(lam).sum()
    T = times[-1] - times[0]
    ll -= mu * T

    dt_max = times[-1] - times
    if abs(p - 1.0) < 1e-6:
        integral = np.log(dt_max + c) - np.log(c)
    else:
        integral = ((dt_max + c) ** (1 - p) - c ** (1 - p)) / (1 - p)
    ll -= float((trig_coef * integral).sum())
    return -ll


def fit_etas(etas_df, mc, max_events=3000):
    df = etas_df[etas_df["ML"] >= mc].copy().tail(max_events)
    if len(df) < 50:
        return np.array([0.1, 0.3, 0.01, 1.1, 1.5])
    times = df["time_days"].values
    mags = df["ML"].values
    x0 = [0.1, 0.3, 0.01, 1.1, 1.5]
    bounds = [(1e-5, 10), (1e-3, 10), (1e-4, 1), (0.5, 2.5), (0.5, 3.0)]
    res = minimize(etas_loglik_vec, x0, args=(times, mags, mc),
                   bounds=bounds, method="L-BFGS-B")
    return res.x if res.success else np.array(x0)


def run_etas(etas_df, meta):
    DASH.update(
        phase="ETAS 估計",
        current_task="最大似然參數估計",
        task_index=0, task_total=1,
        epoch=0, epoch_total=0,
        train_loss=None, val_loss=None, metrics={},
    )
    DASH.render()

    mc = meta["Mc"]
    params = fit_etas(etas_df, mc)
    mu, K, c, p, alpha = params
    dash_log(f"ETAS 參數 (mu,K,c,p,alpha) = {np.round(params, 5).tolist()}")

    t_now = float(etas_df["time_days"].max())
    times = etas_df["time_days"].values
    mags = etas_df["ML"].values

    mask = mags >= mc
    times = times[mask]
    mags = mags[mask]

    dt0 = np.maximum(t_now - times, 0.0)
    trig_coef = K * np.exp(alpha * (mags - mc))
    b_val = float(meta.get("b", 1.0))

    results = {}
    log_data = {}
    for wname, days in TIME_WINDOWS.items():
        results[wname] = {}
        if abs(p - 1.0) < 1e-6:
            integral = np.log(dt0 + days + c) - np.log(dt0 + c)
        else:
            integral = ((dt0 + days + c) ** (1 - p) - (dt0 + c) ** (1 - p)) / (1 - p)

        Lambda_all = float(mu * days + (trig_coef * integral).sum())
        Lambda_all = max(Lambda_all, 0.0)

        for m in MAG_THRESH:
            frac = 10 ** (-b_val * (m - mc)) if m > mc else 1.0
            Lambda_m = Lambda_all * frac
            p_val = 1.0 - np.exp(-Lambda_m)
            results[wname][f"M>={m}"] = float(p_val)
            log_data[f"etas/{wname}/M{m}"] = p_val

    if HAS_SWANLAB and swanlab.get_run() is not None:
        swanlab.log(log_data, step=0)

    with open(os.path.join(OUT_DIR, "etas_probs.json"), "w") as f:
        json.dump({
            "params": params.tolist(),
            "t_now": t_now,
            "probs": results
        }, f, indent=2)

    DASH.update(task_index=1)
    dash_log("ETAS 完成")
    return results


class QuakeSeqDataset(Dataset):
    def __init__(self, X, y, seq_len=SEQ_LEN):
        self.features = X.astype(np.float32)
        self.labels = y.astype(np.float32)
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.features) - self.seq_len)

    def __getitem__(self, idx):
        x = self.features[idx:idx + self.seq_len]
        y = self.labels[idx + self.seq_len - 1]
        return torch.tensor(x), torch.tensor(y)


class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, num_layers,
                            batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


def train_one_lstm(X_train, y_train, X_val, y_val, X_latest,
                   seq_len=SEQ_LEN, epochs=EPOCHS, batch_size=64,
                   tag="", task_idx=0, task_total=0):
    train_ds = QuakeSeqDataset(X_train, y_train, seq_len)
    val_ds = QuakeSeqDataset(X_val, y_val, seq_len)

    if len(train_ds) == 0:
        return None, 0.5, np.array([]), 0.5

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    y_train_used = y_train[seq_len - 1:] if len(y_train) >= seq_len else y_train
    pos = float(y_train_used.sum())
    n_tr = float(len(y_train_used))
    if pos > 0:
        pw_val = min((n_tr - pos) / max(pos, 1.0), 100.0)
        pos_weight = torch.tensor([pw_val]).to(DEVICE)
    else:
        pos_weight = None

    model = LSTMModel(X_train.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val = 1e9
    best_state = None

    for ep in range(epochs):
        model.train()
        tr_loss = 0.0
        n_seen = 0
        for x, y_ in train_loader:
            x, y_ = x.to(DEVICE), y_.to(DEVICE)
            pred = model(x)
            loss = crit(pred, y_)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tr_loss += loss.item() * len(y_)
            n_seen += len(y_)
        tr_loss /= max(n_seen, 1)

        model.eval()
        val_loss = 0.0
        n_v = 0
        with torch.no_grad():
            for x, y_ in val_loader:
                x, y_ = x.to(DEVICE), y_.to(DEVICE)
                pred = model(x)
                val_loss += crit(pred, y_).item() * len(y_)
                n_v += len(y_)
        val_loss /= max(n_v, 1)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        DASH.update(
            phase="LSTM 訓練",
            current_task=tag,
            task_index=task_idx,
            task_total=task_total,
            epoch=ep + 1,
            epoch_total=epochs,
            train_loss=tr_loss,
            val_loss=val_loss,
        )
        DASH.render()

        if HAS_SWANLAB and swanlab.get_run() is not None:
            global_step = task_idx * epochs + ep
            swanlab.log({
                f"{tag}/train_loss": tr_loss,
                f"{tag}/val_loss": val_loss,
            }, step=global_step)
            log_system_scalars(global_step)

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    model.eval()
    preds = []
    with torch.no_grad():
        for x, _ in val_loader:
            preds.append(torch.sigmoid(model(x.to(DEVICE))).cpu().numpy())
    val_preds = np.concatenate(preds) if preds else np.array([])

    if X_latest is not None and len(X_latest) >= seq_len:
        x_last = torch.tensor(
            X_latest[-seq_len:], dtype=torch.float32
        ).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            p_now = torch.sigmoid(model(x_last)).item()
    else:
        p_now = float(val_preds.mean()) if len(val_preds) > 0 else 0.5

    return model, p_now, val_preds, best_val


def run_sequence_models(seq_df):
    DASH.update(
        phase="LSTM 準備",
        current_task="資料前處理中",
        task_index=0, task_total=0,
        epoch=0, epoch_total=0,
        train_loss=None, val_loss=None, metrics={},
    )
    DASH.render()

    feat_cols = [c for c in seq_df.columns if c.startswith("past")] + \
                ["ML", "lat", "lon", "depth"]
    feat_cols = [c for c in feat_cols if c in seq_df.columns]

    df = seq_df.copy()
    df[feat_cols] = df[feat_cols].fillna(0.0)

    X_full = df[feat_cols].values.astype(np.float32)
    n = len(df)
    split = int(n * 0.8)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_full[:split])
    X_val = scaler.transform(X_full[split:]) if split < n else X_train
    X_latest = scaler.transform(X_full[-SEQ_LEN:]) if n >= SEQ_LEN else None

    model_dir = os.path.join(OUT_DIR, "lstm_models")
    scaler_dir = os.path.join(OUT_DIR, "lstm_scalers")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(scaler_dir, exist_ok=True)
    joblib.dump(scaler, os.path.join(scaler_dir, "scaler.pkl"))

    results = {}
    val_info = {}
    all_tasks = []
    for wname in TIME_WINDOWS:
        for m in MAG_THRESH:
            label = f"{wname}_label_M{m}"
            if label in df.columns:
                all_tasks.append((wname, m, label))

    task_total = len(all_tasks)
    for task_idx, (wname, m, label) in enumerate(all_tasks):
        DASH.update(
            phase="LSTM 訓練",
            current_task=label,
            task_index=task_idx,
            task_total=task_total,
            epoch=0,
            epoch_total=EPOCHS,
            train_loss=None,
            val_loss=None,
            metrics={},
        )
        DASH.render()

        y_full = df[label].values.astype(np.float32)
        y_train = y_full[:split]
        y_val = y_full[split:]

        if len(y_train) < SEQ_LEN + 5 or len(y_val) < SEQ_LEN + 5:
            results.setdefault(wname, {})[f"M>={m}"] = 0.5
            continue

        try:
            model, p_now, val_preds, best_val = train_one_lstm(
                X_train, y_train, X_val, y_val, X_latest,
                tag=label, task_idx=task_idx, task_total=task_total
            )
        except Exception as e:
            dash_log(f"[錯誤] {label}: {e}")
            results.setdefault(wname, {})[f"M>={m}"] = 0.5
            continue

        results.setdefault(wname, {})[f"M>={m}"] = float(p_now)

        if len(val_preds) > 0:
            y_val_aligned = y_val[SEQ_LEN - 1: SEQ_LEN - 1 + len(val_preds)]
            val_info[label] = (y_val_aligned, val_preds)
            if len(y_val_aligned) == len(val_preds):
                try:
                    auc = roc_auc_score(y_val_aligned, val_preds)
                    bs = brier_score_loss(y_val_aligned, val_preds)
                    DASH.update(metrics={"val_auc": auc, "val_brier": bs})
                    DASH.render()
                    if HAS_SWANLAB and swanlab.get_run() is not None:
                        swanlab.log({
                            f"{label}/val_auc": auc,
                            f"{label}/val_brier": bs,
                        }, step=0)
                except ValueError:
                    pass

        if model is not None:
            torch.save(model.state_dict(), os.path.join(model_dir, f"{label}.pt"))

    with open(os.path.join(OUT_DIR, "lstm_probs.json"), "w") as f:
        json.dump(results, f, indent=2)

    DASH.update(task_index=task_total)
    dash_log("LSTM 序列模型完成")
    return results, val_info


def run_spatial(spa_df, meta, stations_df):
    DASH.update(
        phase="Spatial 調整",
        current_task="事件密度比調整",
        task_index=0, task_total=1,
        epoch=0, epoch_total=0,
        train_loss=None, val_loss=None, metrics={},
    )
    DASH.render()

    if len(spa_df) == 0:
        return run_baseline(meta)

    spa_df = spa_df.sort_values("datetime").reset_index(drop=True)
    t_max = spa_df["datetime"].max()
    t_recent = t_max - pd.Timedelta(days=365)

    n_recent = int((spa_df["datetime"] >= t_recent).sum())
    span_days = (t_max - spa_df["datetime"].min()).days
    if span_days <= 0:
        return run_baseline(meta)

    avg_annual = len(spa_df) / (span_days / 365.25)
    recent_annual = float(n_recent)
    density_ratio = max(0.5, min(2.0, recent_annual / max(avg_annual, 1e-9)))

    results = {}
    log_data = {}
    for wname, days in TIME_WINDOWS.items():
        results[wname] = {}
        for m in MAG_THRESH:
            base_p = baseline_poisson_prob(meta, days, m)
            if 0 < base_p < 1:
                log_odds = np.log(base_p / (1 - base_p))
                log_odds += 0.3 * np.log(density_ratio)
                p_adj = 1.0 / (1.0 + np.exp(-log_odds))
            else:
                p_adj = base_p
            p_adj = float(np.clip(p_adj, 0, 1))
            results[wname][f"M>={m}"] = p_adj
            log_data[f"spatial/{wname}/M{m}"] = p_adj

    if HAS_SWANLAB and swanlab.get_run() is not None:
        swanlab.log(log_data, step=0)

    with open(os.path.join(OUT_DIR, "spatial_probs.json"), "w") as f:
        json.dump({
            "density_ratio": density_ratio,
            "recent_annual": recent_annual,
            "avg_annual": avg_annual,
            "probs": results
        }, f, indent=2)

    DASH.update(task_index=1)
    dash_log(f"Spatial 完成 (密度比={density_ratio:.3f})")
    return results


def run_ensemble(baseline, etas, lstm, spatial, val_info):
    DASH.update(
        phase="Ensemble 融合",
        current_task="Brier 加權組合",
        task_index=0, task_total=1,
        epoch=0, epoch_total=0,
        train_loss=None, val_loss=None, metrics={},
    )
    DASH.render()

    models_names = ["baseline", "etas", "lstm", "spatial"]
    models_ps = {
        "baseline": baseline,
        "etas": etas,
        "lstm": lstm,
        "spatial": spatial
    }

    ensemble = {}
    log_data = {}
    for wname in TIME_WINDOWS:
        ensemble[wname] = {}
        for m in MAG_THRESH:
            key = f"M>={m}"
            label = f"{wname}_label_M{m}"
            ps = {name: models_ps[name][wname][key] for name in models_names}

            y_val, p_lstm_val = val_info.get(label, (None, None))
            if (y_val is not None and p_lstm_val is not None
                    and len(y_val) == len(p_lstm_val) and len(y_val) > 0):
                briers = {}
                for name in models_names:
                    if name == "lstm":
                        b = float(np.mean((y_val - p_lstm_val) ** 2))
                    else:
                        b = float(np.mean((y_val - ps[name]) ** 2))
                    briers[name] = b
                b_arr = np.array([briers[name] for name in models_names])
                inv = 1.0 / (b_arr + 1e-6)
                w_arr = inv / inv.sum()
                weights = {name: float(w) for name, w in zip(models_names, w_arr)}
            else:
                weights = {name: 0.25 for name in models_names}

            p_ens = sum(weights[name] * ps[name] for name in models_names)
            std = float(np.std(list(ps.values())))

            ensemble[wname][key] = {
                "prob": float(p_ens),
                "std": std,
                "ci95": [float(max(0, p_ens - 1.96 * std)),
                         float(min(1, p_ens + 1.96 * std))],
                "weights": weights,
                "components": ps
            }
            log_data[f"ensemble/{wname}/M{m}"] = p_ens
            for name in models_names:
                log_data[f"ensemble_weights/{wname}_M{m}/{name}"] = weights[name]

    if HAS_SWANLAB and swanlab.get_run() is not None:
        swanlab.log(log_data, step=0)

    with open(os.path.join(OUT_DIR, "ensemble_probs.json"), "w") as f:
        json.dump({"probs": ensemble}, f, indent=2)

    DASH.update(task_index=1)
    dash_log("Ensemble 完成")
    return ensemble


def main():
    if HAS_SWANLAB:
        swanlab.init(
            project="taiwan-eq-models",
            experiment_name=f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
            mode="local",
            logdir=SWANLOG_DIR,
            config={
                "device": str(DEVICE),
                "epochs": EPOCHS,
                "seq_len": SEQ_LEN,
                "batch_size": 64,
                "time_windows": list(TIME_WINDOWS.keys()),
                "mag_thresholds": MAG_THRESH,
            },
        )

    DASH.update(
        phase="資料載入",
        current_task="讀取 parquet / csv 檔案",
        task_index=0, task_total=1,
    )
    DASH.render()

    try:
        meta, full, seq, spa, etas, stations = load_all_data()
        dash_log(
            f"資料載入: {len(full)} 筆事件 | Mc={meta.get('Mc')} | b={meta.get('b')}"
        )

        baseline = run_baseline(meta)
        etas_res = run_etas(etas, meta)
        lstm_res, val_info = run_sequence_models(seq)
        spatial_res = run_spatial(spa, meta, stations)
        ensemble = run_ensemble(baseline, etas_res, lstm_res, spatial_res, val_info)

        summary = {
            "generated_at": datetime.now().isoformat(),
            "models": ["baseline", "etas", "lstm", "spatial", "ensemble"],
            "magnitude_thresholds": MAG_THRESH,
            "time_windows": list(TIME_WINDOWS.keys()),
            "swanlab_logdir": SWANLOG_DIR,
            "output_files": [
                "baseline_probs.json",
                "etas_probs.json",
                "lstm_probs.json",
                "spatial_probs.json",
                "ensemble_probs.json"
            ],
            "notes": (
                "ETAS MLE + conditional intensity integral; "
                "LSTM per-task training; Ensemble Brier-weighted"
            )
        }
        with open(os.path.join(OUT_DIR, "00_summary.json"), "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        DASH.update(phase="全部完成", current_task="-", task_index=1, task_total=1)
        dash_log(f"所有輸出寫入: {OUT_DIR}")

    finally:
        if HAS_SWANLAB:
            try:
                swanlab.finish()
            except Exception:
                pass


if __name__ == "__main__":
    main()
