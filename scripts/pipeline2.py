#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Expanded evaluation for the SusTech revision (R1).
8 NAB server-telemetry streams; 6 detectors incl. Matrix Profile (STUMPY);
5-seed variance; worst-case F1; budget ablation (1/3/5%); paired Wilcoxon
(Fused vs Isolation Forest); energy/carbon on compute streams; vector+png figs.
Run: python3 -I scripts/pipeline2.py <outdir> <figdir>
"""
import sys, os, json, time, gc, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from scipy.stats import wilcoxon
import stumpy

CADENCE_MIN=5; W=36; STRIDE=6; SMOOTH_WIN=18
MAIN_BUDGET=0.03; BUDGETS=[0.01,0.03,0.05]
SEEDS=[42,7,13,101,2024]
P_IDLE,P_PEAK=150.0,350.0; N_SERVERS=100; CI_MEAN=400.0
LBL="data/nab_labels.json"
STREAMS=[  # (name, file, nab_key, family)
 ("machine_temp","data/nab_machine_temp.csv","realKnownCause/machine_temperature_system_failure.csv","thermal"),
 ("ambient_temp","data/nab/ambient_temp.csv","realKnownCause/ambient_temperature_system_failure.csv","thermal"),
 ("cpu_asg","data/nab_cpu_asg.csv","realKnownCause/cpu_utilization_asg_misconfiguration.csv","compute"),
 ("ec2_cpu_5f5533","data/nab/ec2_cpu_5f5533.csv","realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv","compute"),
 ("ec2_cpu_825cc2","data/nab/ec2_cpu_825cc2.csv","realAWSCloudwatch/ec2_cpu_utilization_825cc2.csv","compute"),
 ("rds_cpu_cc0c53","data/nab/rds_cpu_cc0c53.csv","realAWSCloudwatch/rds_cpu_utilization_cc0c53.csv","compute"),
 ("ec2_net_257a54","data/nab/ec2_net_257a54.csv","realAWSCloudwatch/ec2_network_in_257a54.csv","io"),
 ("ec2_latency","data/nab/ec2_latency.csv","realKnownCause/ec2_request_latency_system_failure.csv","latency"),
]
t0=time.time()
def step(m):
    import resource; r=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0
    print(f"[{time.time()-t0:6.1f}s|{r:6.0f}MiB] {m}",flush=True)

def load_series(path):
    df=pd.read_csv(path,usecols=["timestamp","value"],dtype={"value":"float64"},parse_dates=["timestamp"])
    df=df.dropna().drop_duplicates("timestamp").set_index("timestamp").sort_index()
    full=pd.date_range(df.index.min(),df.index.max(),freq=f"{CADENCE_MIN}min")
    return df["value"].reindex(full).interpolate("time",limit=6).ffill().bfill().astype("float32")
def true_labels(index,windows):
    y=pd.Series(0,index=index,dtype="int8")
    for a,b in windows: y.loc[(index>=pd.Timestamp(a))&(index<=pd.Timestamp(b))]=1
    return y
def make_windows(x):
    v=x.values.astype("float32"); n=len(v); s=np.arange(0,n-W+1,STRIDE)
    return np.stack([v[i:i+W] for i in s]).astype("float32"), x.index[s+W//2]
def z(a):
    a=np.asarray(a,float); return (a-np.nanmean(a))/(np.nanstd(a)+1e-9)
def _spread(sw,centers,index):
    s=pd.Series(np.nan,index=index,dtype="float64")
    t=pd.Series(sw,index=centers).groupby(level=0).max(); s.loc[t.index]=t.values
    return s.interpolate("time").ffill().bfill().values
def _feat(Wn):
    F=np.hstack([Wn,np.diff(Wn,axis=1)]).astype("float32")
    return (F-F.mean(0,keepdims=True))/(F.std(0,keepdims=True)+1e-6)

def sc_static(x): return np.abs(z(x.values))
def sc_ewma(x,span=24): return np.abs(x.values-x.ewm(span=span,adjust=False).mean().values)
def sc_iforest(Wn,centers,index,seed):
    clf=IsolationForest(n_estimators=120,random_state=seed,n_jobs=1).fit(Wn)
    return _spread(-clf.score_samples(Wn),centers,index)
def sc_mlp(Wn,centers,index,seed):
    Z=_feat(Wn)
    ae=MLPRegressor(hidden_layer_sizes=(24,8,24),activation="tanh",solver="adam",alpha=1e-4,
        max_iter=200,early_stopping=True,n_iter_no_change=8,random_state=seed).fit(Z,Z)
    return _spread(np.mean((Z-ae.predict(Z))**2,axis=1),centers,index)
def sc_matrixprofile(x,index):
    mp=stumpy.stump(x.values.astype("float64"),m=W)[:,0].astype("float64")  # NN distance
    centers=index[np.arange(len(mp))+W//2]
    return _spread(mp,centers,index)

def build_scores(x,seed,mp_cache):
    Wn,centers=make_windows(x)
    zstat=z(sc_static(x)); zif=z(sc_iforest(Wn,centers,x.index,seed))
    fused=pd.Series((zstat+zif)/2.0,index=x.index).rolling(SMOOTH_WIN,center=True,min_periods=1).mean().values
    ifp=pd.Series(zif,index=x.index).rolling(SMOOTH_WIN,center=True,min_periods=1).mean().values
    sc={"Static 3-sigma":zstat,"EWMA residual":z(sc_ewma(x)),
        "Matrix Profile":mp_cache,"Isolation Forest":zif,
        "Autoencoder":z(sc_mlp(Wn,centers,x.index,seed)),
        "IF+persistence":z(ifp),"Fused (proposed)":z(fused)}
    del Wn; gc.collect(); return sc

def prf(pred,y):
    pred=np.asarray(pred); y=np.asarray(y)
    tp=int(((pred==1)&(y==1)).sum()); fp=int(((pred==1)&(y==0)).sum()); fn=int(((pred==0)&(y==1)).sum())
    p=tp/(tp+fp) if tp+fp else 0.0; r=tp/(tp+fn) if tp+fn else 0.0
    return p,r,(2*p*r/(p+r) if p+r else 0.0)
def thr_budget(zs,b): return float(np.nanquantile(zs,1.0-b))
def lead_times(zs,thr,windows,index):
    fl=zs>thr; out=[]
    for a,b in windows:
        a,b=pd.Timestamp(a),pd.Timestamp(b); m=(index>=a)&(index<=b)
        idx=np.where(m&fl)[0]
        if len(idx): out.append((b-index[idx[0]]).total_seconds()/3600.0)
    return out
def deseason_waste(cpu):
    P=pd.Series(P_IDLE+(P_PEAK-P_IDLE)*cpu.values/100.0,index=cpu.index)
    slot=P.index.hour*60+P.index.minute; chunk=P.index.floor("7D")
    return (P-P.groupby([chunk,slot]).transform("median")).abs()

def main():
    outdir,figdir=sys.argv[1:3]; os.makedirs(outdir,exist_ok=True); os.makedirs(figdir,exist_ok=True)
    labels=json.load(open(LBL))
    series={n:load_series(f) for n,f,k,fam in STREAMS}
    WIN={n:labels[k] for n,f,k,fam in STREAMS}; FAM={n:fam for n,f,k,fam in STREAMS}
    ylab={n:true_labels(series[n].index,WIN[n]) for n in series}
    step(f"loaded {len(series)} streams, {sum(len(WIN[n]) for n in WIN)} events")
    # matrix profile is seed-independent -> cache once per stream
    mp={n:z(sc_matrixprofile(series[n],series[n].index)) for n in series}
    step("matrix profiles computed")

    methods=["Static 3-sigma","EWMA residual","Matrix Profile","Isolation Forest",
             "Autoencoder","IF+persistence","Fused (proposed)"]
    # results[seed][stream][method] = dict(f1@budgets, prec, rec, lead)
    R={}
    for seed in SEEDS:
        R[seed]={}
        for n in series:
            x=series[n]; y=ylab[n]; sc=build_scores(x,seed,mp[n]); R[seed][n]={}
            for m,zs in sc.items():
                d={}
                for b in BUDGETS:
                    thr=thr_budget(zs,b); p,r,f=prf((zs>thr).astype(int),y); d[f"f1@{b}"]=f
                    if abs(b-MAIN_BUDGET)<1e-9:
                        d["precision"],d["recall"],d["f1"]=p,r,f
                        lt=lead_times(zs,thr,WIN[n],x.index); d["lead"]=float(np.mean(lt)) if lt else 0.0
                R[seed][n][m]=d
        step(f"seed {seed} done")

    # ---- aggregate ----
    def macro_over_streams(seed,metric): return {m:float(np.mean([R[seed][n][m][metric] for n in series])) for m in methods}
    # macro-F1 mean/std across seeds (at 3%)
    macroF1={m:[macro_over_streams(s,"f1")[m] for s in SEEDS] for m in methods}
    prec={m:np.mean([macro_over_streams(s,"precision")[m] for s in SEEDS]) for m in methods}
    rec ={m:np.mean([macro_over_streams(s,"recall")[m] for s in SEEDS]) for m in methods}
    lead={m:np.mean([macro_over_streams(s,"lead")[m] for s in SEEDS]) for m in methods}
    # per-stream seed-averaged F1 -> worst-case (min over streams) + significance
    perstreamF1={m:{n:float(np.mean([R[s][n][m]["f1"] for s in SEEDS])) for n in series} for m in methods}
    worstF1={m:min(perstreamF1[m].values()) for m in methods}
    # paired Wilcoxon across streams: Fused vs IF (seed-averaged per-stream F1)
    fused_v=[perstreamF1["Fused (proposed)"][n] for n in series]
    if_v   =[perstreamF1["Isolation Forest"][n] for n in series]
    try: wilp=float(wilcoxon(fused_v,if_v,zero_method="wilcox",alternative="greater").pvalue)
    except Exception as e: wilp=float("nan")
    # budget ablation (macro-F1 mean over seeds) for 3 methods
    ablation={m:{b:float(np.mean([macro_over_streams(s,f"f1@{b}")[m] for s in SEEDS])) for b in BUDGETS}
              for m in ["Isolation Forest","IF+persistence","Fused (proposed)"]}

    # ---- energy/carbon aggregated over compute streams (seed 42) ----
    comp=[n for n in series if FAM[n]=="compute"]; dt_h=CADENCE_MIN/60.0
    energy={}; total_saved={}; total_excess_kwh=0.0
    for m in methods: total_saved[m]=0.0
    for n in comp:
        cpu=series[n]; waste=deseason_waste(cpu); floor=float(waste.median())
        inan=ylab[n].values.astype(bool); exc=np.clip(waste.values-floor,0,None)
        if inan.sum()==0: continue
        me=float(exc[inan].mean()); total_excess_kwh+=float(exc[inan].sum()*dt_h*N_SERVERS/1000.0)
        for m in methods:
            Lm=float(np.mean([R[s][n][m]["lead"] for s in SEEDS]))
            pm=float(np.mean([R[s][n][m]["precision"] for s in SEEDS]))
            total_saved[m]+=me*Lm*N_SERVERS*pm/1000.0
    for m in methods: energy[m]=dict(energy_saved_kwh=total_saved[m],carbon_kg=total_saved[m]*CI_MEAN/1000.0)
    prop_saved=total_saved["Fused (proposed)"]; prop_carbon=prop_saved*CI_MEAN/1000.0
    step(f"energy: proposed {prop_saved:.0f} kWh / {prop_carbon:.0f} kg over {len(comp)} compute streams")

    # ---- save metrics ----
    main_tbl=[]
    for m in methods:
        main_tbl.append(dict(method=m,precision=round(prec[m],3),recall=round(rec[m],3),
            macro_f1_mean=round(float(np.mean(macroF1[m])),3),macro_f1_std=round(float(np.std(macroF1[m])),3),
            worst_f1=round(worstF1[m],3),lead_h=round(lead[m],1),
            energy_kwh=round(energy[m]["energy_saved_kwh"],1),carbon_kg=round(energy[m]["carbon_kg"],1)))
    metrics=dict(n_streams=len(series),n_events=sum(len(WIN[n]) for n in WIN),seeds=SEEDS,budgets=BUDGETS,
        families={fam:[n for n in series if FAM[n]==fam] for fam in set(FAM.values())},
        main_table=main_tbl, ablation=ablation, wilcoxon_fused_gt_if_p=wilp,
        perstream_f1=perstreamF1, energy=dict(proposed_saved_kwh=round(prop_saved,1),
            proposed_carbon_kg=round(prop_carbon,1),total_observed_excess_kwh=round(total_excess_kwh,1),
            compute_streams=comp,ci_gco2_kwh=CI_MEAN,n_servers=N_SERVERS,p_idle=P_IDLE,p_peak=P_PEAK),
        runtime_s=round(time.time()-t0,1))
    json.dump(metrics,open(f"{outdir}/metrics_r1.json","w"),indent=2)
    pd.DataFrame(main_tbl).to_csv(f"{outdir}/main_table_r1.csv",index=False)

    print("\n=== MAIN TABLE (8 streams, 5 seeds, 3% budget) ===")
    print(pd.DataFrame(main_tbl).to_string(index=False))
    print("\nAblation macro-F1:"); 
    for m in ablation: print(" ",m,{b:round(v,3) for b,v in ablation[m].items()})
    print(f"\nWilcoxon Fused>IF p={wilp:.4f}")
    print("worst-stream F1:",{m:round(worstF1[m],3) for m in methods})

    # ================= FIGURES (vector pdf + png) =================
    SEED0=42
    plt.rcParams.update({"font.size":8,"axes.titlesize":9,"axes.labelsize":8,"xtick.labelsize":7,
        "ytick.labelsize":7,"legend.fontsize":7,"figure.dpi":300,"savefig.dpi":300,
        "axes.grid":True,"grid.alpha":0.3,"grid.linewidth":0.4,"pdf.fonttype":42})
    C_SIG="#1f3b73";C_ANOM="#c43b3b";C_BAND="#f2c14e";C_OK="#3a8a5f";C_ALT="#7a52a3";C_MP="#b5651d"
    def savefig(fig,name): 
        fig.savefig(f"{figdir}/{name}.pdf",bbox_inches="tight"); fig.savefig(f"{figdir}/{name}.png",bbox_inches="tight"); plt.close(fig)
    sc0={n:build_scores(series[n],SEED0,mp[n]) for n in series}

    # Fig1: telemetry + detections (machine_temp)
    x=series["machine_temp"]; zs=sc0["machine_temp"]["Isolation Forest"]; thr=thr_budget(zs,MAIN_BUDGET); fl=zs>thr
    fig,ax=plt.subplots(figsize=(7,3),constrained_layout=True)
    ax.plot(x.index,x.values,lw=0.5,color=C_SIG,label="Machine temperature")
    for i,(a,b) in enumerate(WIN["machine_temp"]):
        ax.axvspan(pd.Timestamp(a),pd.Timestamp(b),color=C_BAND,alpha=0.35,label="Ground-truth anomaly" if i==0 else None)
    ax.scatter(x.index[fl],x.values[fl],s=5,color=C_ANOM,zorder=5,label="Detected (Isolation Forest)")
    ax.set_xlabel("Date"); ax.set_ylabel("Temperature (\u00b0F)"); ax.set_ylim(-8,118)
    ax.set_title("Server thermal telemetry with detected anomalies")
    for l in ax.get_xticklabels(): l.set_rotation(30); l.set_ha("right")
    ax.legend(loc="lower center",ncol=3,framealpha=0.9); savefig(fig,"fig1_telemetry_anomalies")

    # Fig2: PR curve (machine_temp) proposed vs baselines incl MP
    y=ylab["machine_temp"]; K=np.linspace(0.5,6.0,45)
    fig,ax=plt.subplots(figsize=(3.3,2.5),constrained_layout=True)
    for m,col,ls in [("Isolation Forest",C_ANOM,"-"),("Autoencoder",C_ALT,"--"),
                     ("Matrix Profile",C_MP,"-."),("Static 3-sigma",C_SIG,":")]:
        zm=sc0["machine_temp"][m]; ps=[];rs=[]
        for k in K: p,r,_=prf((zm>k).astype(int),y); ps.append(p); rs.append(r)
        o=np.argsort(rs); ax.plot(np.array(rs)[o],np.array(ps)[o],ls,color=col,lw=1.1,label=m)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0,1.02); ax.set_ylim(0,1.05)
    ax.set_title("Precision\u2013recall (thermal)"); ax.legend(loc="lower left",framealpha=0.9); savefig(fig,"fig2_pr_curve")

    # Fig3: lead-time vs threshold (two streams, proposed)
    fig,ax=plt.subplots(figsize=(3.3,2.5),constrained_layout=True); ax2=ax.twinx()
    for n,col in [("machine_temp",C_ANOM),("cpu_asg",C_ALT)]:
        zm=sc0[n]["Isolation Forest"]; idx=series[n].index; yy=ylab[n]; lt=[];f1=[]
        for k in K:
            l=lead_times(zm,k,WIN[n],idx); lt.append(np.mean(l) if l else np.nan)
            _,_,f=prf((zm>k).astype(int),yy); f1.append(f)
        ax.plot(K,lt,"-",color=col,lw=1.2,label=f"lead-time ({n.split('_')[0]})"); ax2.plot(K,f1,":",color=col,lw=1.0)
    ax.set_xlabel("Threshold k ( \u03c4 = \u03bc + k\u03c3 )"); ax.set_ylabel("Mean lead-time (h)")
    ax2.set_ylabel("F1 (dotted)"); ax2.set_ylim(0,1.05); ax.set_title("Lead-time vs. detection threshold")
    ax.legend(loc="upper right",framealpha=0.9); savefig(fig,"fig3_leadtime_threshold")

    # Fig4: energy waste (cpu_asg) single-column
    cpu=series["cpu_asg"]; waste=deseason_waste(cpu); daily=(waste*N_SERVERS/1000.0*dt_h).resample("1D").sum()
    wa,wb=pd.Timestamp(WIN["cpu_asg"][0][0]),pd.Timestamp(WIN["cpu_asg"][0][1]); lo,hi=wa-pd.Timedelta("8D"),wb+pd.Timedelta("1D")
    zc=sc0["cpu_asg"]["Isolation Forest"]; thrc=thr_budget(zc,MAIN_BUDGET)
    iw=np.where((cpu.index>=wa)&(cpu.index<=wb)&(zc>thrc))[0]; ta=cpu.index[iw[0]] if len(iw) else wa
    seg=daily.loc[lo:hi]
    fig,ax=plt.subplots(figsize=(3.5,2.7),constrained_layout=True)
    ax.bar(seg.index,seg.values,width=0.9,color=C_SIG,alpha=0.85,label="Daily energy waste")
    ax.axhline(float(daily.median()),color="0.35",lw=1.0,ls=":",label="Normal baseline")
    ax.axvspan(wa,wb,color=C_ANOM,alpha=0.15,label="Ground-truth anomaly")
    ax.axvline(ta,color=C_OK,lw=1.4,ls="--",label="Isolation Forest first alarm")
    ax.set_xlim(lo,hi); ax.xaxis.set_major_locator(mdates.DayLocator(interval=4)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.set_xlabel("Date"); ax.set_ylabel("Energy waste (kWh/day, N=100)"); ax.set_title("Daily energy-waste and detection")
    for l in ax.get_xticklabels(): l.set_rotation(30); l.set_ha("right")
    ax.legend(loc="upper left",framealpha=0.9,fontsize=6.5); savefig(fig,"fig4_energy_waste")
    step("figures (pdf+png) written")

if __name__=="__main__": main()
