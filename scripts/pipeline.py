#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AIOps for Sustainable Data Centers -- detection pipeline.
Deterministic, CPU-only. Produces figures (300 dpi), CSVs, and metrics.json.
Run:  python3 -I scripts/pipeline.py <thermal_csv> <cpu_csv> <labels_json> <outdir> <figdir>
"""
import sys, os, json, time, gc
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor

SEED = 42
np.random.seed(SEED)

# ----- resource/config -----
CADENCE_MIN = 5
W = 36            # window length (3.0 h)
STRIDE = 6        # 30-min stride -> caps #windows
BUDGET = 0.03     # operational alarm budget: flag top 3% most-anomalous points
SMOOTH_WIN = 18   # persistence smoothing of proposed score (18*5min = 90 min)
K_GRID = np.linspace(0.5, 6.0, 45)   # dynamic-threshold sweep (std units)
# Illustrative server power model (SPECpower-style linear), documented as illustrative:
P_IDLE, P_PEAK = 150.0, 350.0        # W per server
N_SERVERS = 100                      # illustrative fleet
CI_MEAN = 400.0                      # gCO2e/kWh illustrative grid carbon intensity

t0 = time.time()
def step(msg, mem=True):
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0  # MiB on Linux
    print(f"[{time.time()-t0:6.1f}s | peakRSS {rss:7.1f} MiB] {msg}", flush=True)

# ---------------------------------------------------------------- load + clean
def load_series(path):
    df = pd.read_csv(path, usecols=["timestamp","value"],
                     dtype={"value":"float64"}, parse_dates=["timestamp"])
    df = df.dropna().drop_duplicates("timestamp").set_index("timestamp").sort_index()
    full = pd.date_range(df.index.min(), df.index.max(), freq=f"{CADENCE_MIN}min")
    s = df["value"].reindex(full).interpolate("time", limit=6).ffill().bfill()
    return s.astype("float32")

def true_labels(index, windows):
    y = pd.Series(0, index=index, dtype="int8")
    for a,b in windows:
        y.loc[(index>=pd.Timestamp(a)) & (index<=pd.Timestamp(b))] = 1
    return y

# ---------------------------------------------------------------- windows
def make_windows(x):
    vals = x.values.astype("float32")
    n = len(vals)
    starts = np.arange(0, n-W+1, STRIDE)
    Wn = np.stack([vals[i:i+W] for i in starts]).astype("float32")
    centers = x.index[starts + W//2]
    return Wn, centers, starts

# ---------------------------------------------------------------- scorers
def z(a):
    a = np.asarray(a, dtype="float64"); m, sd = np.nanmean(a), np.nanstd(a)+1e-9
    return (a-m)/sd

def score_static(x):                      # Baseline B1: global z-score magnitude
    return np.abs(z(x.values))

def score_ewma(x, span=24):               # Baseline B2: EWMA forecast residual
    fc = x.ewm(span=span, adjust=False).mean()
    return np.abs(x.values - fc.values).astype("float64")

def score_iforest(Wn, centers, index):    # Baseline B3: Isolation Forest on windows
    clf = IsolationForest(n_estimators=120, contamination="auto",
                          random_state=SEED, n_jobs=1).fit(Wn)
    sw = -clf.score_samples(Wn)           # higher = more anomalous
    return _spread_window_scores(sw, centers, index)

def _feat(Wn):
    """Window features: standardized values + first difference (temporal context)."""
    d = np.diff(Wn, axis=1)
    F = np.hstack([Wn, d]).astype("float32")
    mu = F.mean(0, keepdims=True); sd = F.std(0, keepdims=True)+1e-6
    return (F-mu)/sd

def score_mlp_ae(Wn, centers, index, bottleneck=8):   # PROPOSED: compact MLP autoencoder
    Z = _feat(Wn)
    ae = MLPRegressor(hidden_layer_sizes=(24, bottleneck, 24),
                      activation="tanh", solver="adam", alpha=1e-4,
                      max_iter=200, early_stopping=True, n_iter_no_change=8,
                      random_state=SEED).fit(Z, Z)
    recon = ae.predict(Z)
    err = np.mean((Z-recon)**2, axis=1)          # reconstruction error = anomaly score (eq.1)
    return _spread_window_scores(err, centers, index), err

def score_pca_ae(Wn, centers, index, latent=6):       # ablation: linear (PCA) autoencoder
    Z = _feat(Wn)
    pca = PCA(n_components=latent, random_state=SEED).fit(Z)
    recon = pca.inverse_transform(pca.transform(Z))
    err = np.mean((Z-recon)**2, axis=1)
    return _spread_window_scores(err, centers, index), err

def _spread_window_scores(sw, centers, index):
    """Map per-window scores to a per-timestamp series (max over covering windows)."""
    s = pd.Series(np.nan, index=index, dtype="float64")
    tmp = pd.Series(sw, index=centers)
    tmp = tmp.groupby(level=0).max()
    s.loc[tmp.index] = tmp.values
    return s.interpolate("time").ffill().bfill().values

# ---------------------------------------------------------------- evaluation
def prf_pointwise(pred, y):
    """Strict point-wise precision/recall/F1 (no point-adjustment)."""
    pred = np.asarray(pred); y = np.asarray(y)
    tp = int(((pred==1)&(y==1)).sum()); fp = int(((pred==1)&(y==0)).sum())
    fn = int(((pred==0)&(y==1)).sum())
    prec = tp/(tp+fp) if tp+fp else 0.0
    rec  = tp/(tp+fn) if tp+fn else 0.0
    f1   = 2*prec*rec/(prec+rec) if prec+rec else 0.0
    return prec, rec, f1

def threshold_at_budget(scores_z, budget):
    """Threshold so that ~budget fraction of points are flagged (precision@k style)."""
    return float(np.nanquantile(scores_z, 1.0-budget))

def lead_times(scores_z, thr, windows, index):
    """Lead time (h) from first in-window alarm to the end-of-event reference."""
    flags = scores_z > thr
    out = []
    for a,b in windows:
        a,b = pd.Timestamp(a), pd.Timestamp(b)
        m = (index>=a) & (index<=b)
        idx = np.where(m & flags)[0]
        if len(idx):
            out.append((b - index[idx[0]]).total_seconds()/3600.0)
    return out  # one entry per detected event

def event_detection(scores_z, thr, windows, index):
    flags = scores_z > thr; hit=0
    for a,b in windows:
        m = (index>=pd.Timestamp(a)) & (index<=pd.Timestamp(b))
        if (m & flags).any(): hit+=1
    return hit

def operating_point(scores_z, y, windows, index, budget=BUDGET):
    """Evaluate at a fixed operational alarm budget (top-`budget` fraction flagged)."""
    thr = threshold_at_budget(scores_z, budget)
    p,r,f = prf_pointwise((scores_z>thr).astype(int), y)
    return dict(precision=p, recall=r, f1=f, thr=thr, budget=budget)

# ---------------------------------------------------------------- power / energy
def power_from_cpu(cpu):
    return (P_IDLE + (P_PEAK-P_IDLE)*cpu.values/100.0).astype("float64")  # W/server

def deseasonalized_waste(cpu):
    """Waste rate = |power - expected|, where expected is a robust time-of-day profile
    (weekly chunk x minute-of-day median). Removes diurnal cycle and slow autoscaling
    ramps so that sustained anomalies (not normal load) register as waste. W/server."""
    P = pd.Series(power_from_cpu(cpu), index=cpu.index)
    slot = P.index.hour*60 + P.index.minute
    chunk = P.index.floor("7D")
    profile = P.groupby([chunk, slot]).transform("median")      # normal diurnal envelope
    return (P - profile).abs()                                   # W/server waste rate

# ================================================================ MAIN
def main():
    thermal_csv, cpu_csv, labels_json, outdir, figdir = sys.argv[1:6]
    os.makedirs(outdir, exist_ok=True); os.makedirs(figdir, exist_ok=True)
    labels = json.load(open(labels_json))
    WIN = {
        "thermal": labels["realKnownCause/machine_temperature_system_failure.csv"],
        "cpu":     labels["realKnownCause/cpu_utilization_asg_misconfiguration.csv"],
    }
    step("config loaded")

    series = {"thermal": load_series(thermal_csv), "cpu": load_series(cpu_csv)}
    for nm,s in series.items():
        step(f"loaded {nm}: shape={s.shape} mem={s.memory_usage()/1e6:.2f}MB")

    results = {}      # per-stream per-method metrics
    cache = {}        # keep proposed scores/flags for figures
    for nm, s in series.items():
        y = true_labels(s.index, WIN[nm])
        Wn, centers, starts = make_windows(s)
        step(f"{nm}: {Wn.shape[0]} windows x {Wn.shape[1]}")

        sc = {}
        sc["Static 3-sigma"]      = z(score_static(s))
        sc["EWMA residual"]       = z(score_ewma(s))
        z_if                      = z(score_iforest(Wn, centers, s.index))
        sc["Isolation Forest"]    = z_if
        ae_pt, ae_win             = score_mlp_ae(Wn, centers, s.index)
        sc["Autoencoder"]         = z(ae_pt)
        # PROPOSED: two-view fusion (magnitude residual + contextual IF) + persistence
        fused = (sc["Static 3-sigma"] + z_if) / 2.0
        fused = pd.Series(fused, index=s.index).rolling(
                    SMOOTH_WIN, center=True, min_periods=1).mean().values
        sc["Fused (proposed)"]    = z(fused)

        res = {}
        for mname, zs in sc.items():
            m = operating_point(zs, y, WIN[nm], s.index)
            lt = lead_times(zs, m["thr"], WIN[nm], s.index)
            m["lead_time_h_mean"] = float(np.mean(lt)) if lt else 0.0
            m["events_detected"]  = event_detection(zs, m["thr"], WIN[nm], s.index)
            m["events_total"]     = len(WIN[nm])
            res[mname] = m
        results[nm] = res
        cache[nm] = dict(series=s, y=y, scores=sc, win=WIN[nm],
                         ae_win=ae_win, centers=centers, starts=starts)
        step(f"{nm}: scored 4 methods")
        del Wn; gc.collect()

    # ---- macro-average across streams (main comparison table) ----
    methods = list(cache["thermal"]["scores"].keys())
    macro = {}
    for mname in methods:
        macro[mname] = {kk: float(np.mean([results[nm][mname][kk]
                        for nm in series])) for kk in ["precision","recall","f1","lead_time_h_mean"]}

    # ---- energy & carbon on CPU/power channel, tied to proposed lead-time ----
    cpu = series["cpu"]
    waste = deseasonalized_waste(cpu)                       # W/server waste rate
    dt_h = CADENCE_MIN/60.0
    in_anom = true_labels(cpu.index, WIN["cpu"]).values.astype(bool)
    floor_w = float(waste.median())                        # normal background waste
    excess = np.clip(waste.values - floor_w, 0, None)      # anomalous excess (W/server)
    mean_excess_anom = float(excess[in_anom].mean())       # mean excess during the event
    prop = results["cpu"]["Fused (proposed)"]
    L_cpu = prop["lead_time_h_mean"]
    # eq.3: actionable energy saved = excess power x lead-time x fleet x precision
    #       (savings are realizable only for alarms precise enough to act on)
    energy_saved_kwh = mean_excess_anom * L_cpu * N_SERVERS * prop["precision"] / 1000.0
    carbon_avoided_kg = energy_saved_kwh * CI_MEAN / 1000.0            # eq.4
    total_waste_kwh = float(excess[in_anom].sum()*dt_h*N_SERVERS/1000.0)  # total event excess
    step(f"energy_saved={energy_saved_kwh:.1f}kWh carbon={carbon_avoided_kg:.1f}kg")

    # per-method actionable energy-saved (scales with lead-time and precision)
    for mname in methods:
        r = results["cpu"][mname]
        es = mean_excess_anom*r["lead_time_h_mean"]*N_SERVERS*r["precision"]/1000.0
        macro[mname]["energy_saved_kwh"] = es
        macro[mname]["carbon_avoided_kg"] = es*CI_MEAN/1000.0

    # ================= FIGURES =================
    plt.rcParams.update({"font.size":8,"axes.titlesize":9,"axes.labelsize":8,
                         "xtick.labelsize":7,"ytick.labelsize":7,"legend.fontsize":7,
                         "figure.dpi":300,"savefig.dpi":300,"axes.grid":True,
                         "grid.alpha":0.3,"grid.linewidth":0.4})
    C_SIG="#1f3b73"; C_ANOM="#c43b3b"; C_BAND="#f2c14e"; C_OK="#3a8a5f"; C_ALT="#7a52a3"

    # Fig 1: telemetry + detected anomalies overlay (thermal)
    th = cache["thermal"]; s = th["series"]
    zs = th["scores"]["Fused (proposed)"]; thr1 = results["thermal"]["Fused (proposed)"]["thr"]
    flags = zs > thr1
    fig,ax = plt.subplots(figsize=(7,3), constrained_layout=True)
    ax.plot(s.index, s.values, lw=0.5, color=C_SIG, label="Machine temperature")
    for i,(a,b) in enumerate(th["win"]):
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=C_BAND, alpha=0.35,
                   label="Ground-truth anomaly" if i==0 else None)
    ax.scatter(s.index[flags], s.values[flags], s=5, color=C_ANOM, zorder=5,
               label="Detected (proposed)")
    ax.set_xlabel("Date"); ax.set_ylabel("Temperature (\u00b0F)")
    ax.set_ylim(-8, 118)
    ax.set_title("Server thermal telemetry with detected anomalies")
    for lab in ax.get_xticklabels(): lab.set_rotation(30); lab.set_ha("right")
    ax.legend(loc="lower center", framealpha=0.9, ncol=3)
    fig.savefig(f"{figdir}/fig1_telemetry_anomalies.png", bbox_inches="tight"); plt.close(fig)

    # Fig 2: Precision-Recall curve (thermal) proposed vs baselines
    fig,ax = plt.subplots(figsize=(3.3,2.5), constrained_layout=True)
    for mname,col,ls in [("Fused (proposed)",C_ANOM,"-"),("Isolation Forest",C_ALT,"--"),
                         ("EWMA residual",C_OK,"-."),("Static 3-sigma",C_SIG,":")]:
        zsm = th["scores"][mname]; ps=[]; rs=[]
        for k in K_GRID:
            p,r,_ = prf_pointwise((zsm>k).astype(int), th["y"])
            ps.append(p); rs.append(r)
        order=np.argsort(rs)
        ax.plot(np.array(rs)[order], np.array(ps)[order], ls, color=col, lw=1.1, label=mname)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0,1.02); ax.set_ylim(0,1.05)
    ax.set_title("Precision\u2013recall (thermal)")
    ax.legend(loc="lower left", framealpha=0.9)
    fig.savefig(f"{figdir}/fig2_pr_curve.png", bbox_inches="tight"); plt.close(fig)

    # Fig 3: daily energy-waste (deseasonalized) with anomaly band + detection marker
    waste_kwh_fleet = waste * N_SERVERS / 1000.0 * dt_h     # kWh per sample, fleet
    daily = waste_kwh_fleet.resample("1D").sum()
    wa, wb = pd.Timestamp(WIN["cpu"][0][0]), pd.Timestamp(WIN["cpu"][0][1])
    lo, hi = wa - pd.Timedelta("8D"), wb + pd.Timedelta("1D")
    zcpu = cache["cpu"]["scores"]["Fused (proposed)"]; thrc = results["cpu"]["Fused (proposed)"]["thr"]
    idxw = np.where((cpu.index>=wa)&(cpu.index<=wb)&(zcpu>thrc))[0]
    t_alarm = cpu.index[idxw[0]] if len(idxw) else wa
    seg = daily.loc[lo:hi]
    import matplotlib.dates as mdates
    fig,ax = plt.subplots(figsize=(3.5,2.7), constrained_layout=True)   # single-column
    ax.bar(seg.index, seg.values, width=0.9, color=C_SIG, alpha=0.85, label="Daily energy waste")
    ax.axhline(float(daily.median()), color="0.35", lw=1.0, ls=":", label="Normal baseline")
    ax.axvspan(wa, wb, color=C_ANOM, alpha=0.15, label="Ground-truth anomaly")
    ax.axvline(t_alarm, color=C_OK, lw=1.4, ls="--", label="Proposed first alarm")
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.set_xlabel("Date"); ax.set_ylabel("Energy waste (kWh/day, N=100)")
    ax.set_title("Daily energy-waste and detection")
    for lab in ax.get_xticklabels(): lab.set_rotation(30); lab.set_ha("right")
    ax.legend(loc="upper left", framealpha=0.9, fontsize=6.5)
    fig.savefig(f"{figdir}/fig3_energy_waste.png", bbox_inches="tight"); plt.close(fig)

    # Fig 4: detection lead-time vs threshold k (proposed, both streams)
    fig,ax = plt.subplots(figsize=(3.3,2.5), constrained_layout=True)
    ax2 = ax.twinx()
    for nm,col in [("thermal",C_ANOM),("cpu",C_ALT)]:
        zsm = cache[nm]["scores"]["Fused (proposed)"]; w = cache[nm]["win"]; idx=cache[nm]["series"].index
        lt=[]; f1=[]
        for k in K_GRID:
            l = lead_times(zsm, k, w, idx); lt.append(np.mean(l) if l else np.nan)
            _,_,f = prf_pointwise((zsm>k).astype(int), cache[nm]["y"]); f1.append(f)
        ax.plot(K_GRID, lt, "-", color=col, lw=1.2, label=f"lead-time ({nm})")
        ax2.plot(K_GRID, f1, ":", color=col, lw=1.0)
    ax.set_xlabel("Threshold k ( \u03c4 = \u03bc + k\u03c3 )"); ax.set_ylabel("Mean lead-time (h)")
    ax2.set_ylabel("F1 (dotted)"); ax2.set_ylim(0,1.05)
    ax.set_title("Lead-time vs. detection threshold")
    ax.legend(loc="upper right", framealpha=0.9)
    fig.savefig(f"{figdir}/fig4_leadtime_threshold.png", bbox_inches="tight"); plt.close(fig)
    step("figures written")

    # ================= EXPORTS =================
    rows=[]
    for mname in methods:
        d=macro[mname]
        rows.append(dict(model=mname, precision=round(d["precision"],3),
            recall=round(d["recall"],3), f1=round(d["f1"],3),
            lead_time_h=round(d["lead_time_h_mean"],2),
            energy_saved_kwh=round(d["energy_saved_kwh"],1),
            carbon_avoided_kgco2e=round(d["carbon_avoided_kg"],1)))
    comp=pd.DataFrame(rows); comp.to_csv(f"{outdir}/model_comparison.csv", index=False)
    daily.rename("energy_waste_kwh_fleet").to_csv(f"{outdir}/daily_energy_waste.csv")

    metrics=dict(
        seed=SEED, window=W, stride=STRIDE, cadence_min=CADENCE_MIN,
        power_model=dict(p_idle_w=P_IDLE, p_peak_w=P_PEAK, n_servers=N_SERVERS, ci_gco2_kwh=CI_MEAN),
        datasets=dict(
            thermal=dict(slug="boltzmannbrain/nab", file="realKnownCause/machine_temperature_system_failure.csv",
                         rows=int(series['thermal'].shape[0]), events=len(WIN['thermal'])),
            cpu=dict(slug="boltzmannbrain/nab", file="realKnownCause/cpu_utilization_asg_misconfiguration.csv",
                     rows=int(series['cpu'].shape[0]), events=len(WIN['cpu']))),
        per_stream=results, macro=macro,
        energy=dict(mean_excess_w_per_server=round(mean_excess_anom,1),
                    proposed_lead_time_h=round(L_cpu,2),
                    energy_saved_kwh=round(energy_saved_kwh,1),
                    carbon_avoided_kgco2e=round(carbon_avoided_kg,1),
                    total_observed_waste_kwh=round(total_waste_kwh,1)),
        runtime_s=round(time.time()-t0,1))
    json.dump(metrics, open(f"{outdir}/metrics.json","w"), indent=2)
    step("metrics.json + CSVs written")
    print("\n=== MACRO TABLE ==="); print(comp.to_string(index=False))
    print("\nenergy_saved_kwh", round(energy_saved_kwh,1),
          "carbon_kg", round(carbon_avoided_kg,1),
          "mean_excess_W", round(mean_excess_anom,1), "L_cpu_h", round(L_cpu,2))

if __name__ == "__main__":
    main()
