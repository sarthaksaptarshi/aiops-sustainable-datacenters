#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multivariate case study (SMD) for the SusTech camera-ready.
Train-on-normal detectors on the 38-dim Server Machine Dataset; strict
point-wise best-F1 (NO point-adjust), 3 seeds. Confirms the adopted
Isolation Forest extends to multivariate server telemetry.
Run: python3 -I scripts/pipeline_smd.py <outdir> <figdir>
"""
import sys, os, json, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_curve

ENTITIES=["machine-1-1","machine-2-1","machine-3-2","machine-1-6"]
SEEDS=[42,7,13]
BUDGET=0.05
t0=time.time()
def step(m):
    import resource; r=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0
    print(f"[{time.time()-t0:6.1f}s|{r:6.0f}MiB] {m}",flush=True)

def load(ent):
    tr=np.loadtxt(f"data/smd/train/{ent}.txt",delimiter=",",dtype="float32")
    te=np.loadtxt(f"data/smd/test/{ent}.txt",delimiter=",",dtype="float32")
    y =np.loadtxt(f"data/smd/test_label/{ent}.txt",delimiter=",",dtype="int8")
    mu,sd=tr.mean(0,keepdims=True),tr.std(0,keepdims=True)+1e-6
    return (tr-mu)/sd,(te-mu)/sd,y

def best_f1(score,y):
    p,r,_=precision_recall_curve(y,score); f=2*p*r/(p+r+1e-12); return float(np.nanmax(f))
def f1_at_budget(score,y,b=BUDGET):
    thr=np.quantile(score,1-b); pred=(score>thr).astype(int)
    tp=int(((pred==1)&(y==1)).sum()); fp=int(((pred==1)&(y==0)).sum()); fn=int(((pred==0)&(y==1)).sum())
    pr=tp/(tp+fp) if tp+fp else 0; rc=tp/(tp+fn) if tp+fn else 0
    return (2*pr*rc/(pr+rc) if pr+rc else 0.0)

def score_if(tr,te,seed):
    clf=IsolationForest(n_estimators=100,random_state=seed,n_jobs=1).fit(tr)
    return -clf.score_samples(te)
def score_pca(tr,te,k=10):
    p=PCA(n_components=k,random_state=0).fit(tr)
    rec=p.inverse_transform(p.transform(te)); return np.mean((te-rec)**2,axis=1)
def score_maha(tr,te):
    mu=tr.mean(0); cov=np.cov(tr,rowvar=False)+1e-3*np.eye(tr.shape[1])
    ic=np.linalg.pinv(cov); d=te-mu
    return np.einsum("ij,jk,ik->i",d,ic,d)
def score_ae(tr,te,seed):
    ae=MLPRegressor(hidden_layer_sizes=(32,8,32),activation="tanh",solver="adam",alpha=1e-4,
        max_iter=150,early_stopping=True,n_iter_no_change=6,random_state=seed).fit(tr,tr)
    return np.mean((te-ae.predict(te))**2,axis=1)

def main():
    outdir,figdir=sys.argv[1:3]; os.makedirs(outdir,exist_ok=True); os.makedirs(figdir,exist_ok=True)
    data={e:load(e) for e in ENTITIES}
    prev={e:float(data[e][2].mean()) for e in ENTITIES}
    step(f"loaded {len(ENTITIES)} SMD entities, 38-dim; test anomaly prevalence "
         f"{np.mean(list(prev.values()))*100:.1f}% mean")
    methods=["PCA","Mahalanobis","Autoencoder","Isolation Forest"]
    # results[method][entity] = list over seeds of best-F1 ; deterministic ones single
    res={m:{e:[] for e in ENTITIES} for m in methods}
    budg={m:{e:[] for e in ENTITIES} for m in methods}
    for e in ENTITIES:
        tr,te,y=data[e]
        # deterministic baselines (seed-independent)
        s_pca=score_pca(tr,te); s_mah=score_maha(tr,te)
        res["PCA"][e]=[best_f1(s_pca,y)]; budg["PCA"][e]=[f1_at_budget(s_pca,y)]
        res["Mahalanobis"][e]=[best_f1(s_mah,y)]; budg["Mahalanobis"][e]=[f1_at_budget(s_mah,y)]
        for seed in SEEDS:
            s_if=score_if(tr,te,seed); s_ae=score_ae(tr,te,seed)
            res["Isolation Forest"][e].append(best_f1(s_if,y)); budg["Isolation Forest"][e].append(f1_at_budget(s_if,y))
            res["Autoencoder"][e].append(best_f1(s_ae,y)); budg["Autoencoder"][e].append(f1_at_budget(s_ae,y))
        step(f"{e} done (prev {prev[e]*100:.1f}%)")

    table=[]
    for m in methods:
        per=[np.mean(res[m][e]) for e in ENTITIES]          # entity means
        allseed=[v for e in ENTITIES for v in res[m][e]]     # for std over seeds+entities
        table.append(dict(method=m,
            bestF1_macro=round(float(np.mean(per)),3),
            bestF1_std=round(float(np.std([np.mean(res[m][e]) for e in ENTITIES])),3),
            worst_entity=round(float(np.min(per)),3),
            f1_budget_macro=round(float(np.mean([np.mean(budg[m][e]) for e in ENTITIES])),3)))
    metrics=dict(dataset="SMD (Server Machine Dataset)", license="MIT",
        entities=ENTITIES, n_channels=38, seeds=SEEDS, budget=BUDGET,
        mean_test_prevalence=round(float(np.mean(list(prev.values()))),4),
        protocol="strict point-wise best-F1, no point-adjust; train-on-normal",
        table=table, per_entity_bestF1={m:{e:round(float(np.mean(res[m][e])),3) for e in ENTITIES} for m in methods},
        runtime_s=round(time.time()-t0,1))
    json.dump(metrics,open(f"{outdir}/metrics_smd.json","w"),indent=2)
    pd.DataFrame(table).to_csv(f"{outdir}/smd_table.csv",index=False)
    print("\n=== SMD multivariate (best point-wise F1, no point-adjust, 3 seeds) ===")
    print(pd.DataFrame(table).to_string(index=False))

    # compact vector figure: per-entity best-F1, grouped bars (IF highlighted)
    plt.rcParams.update({"font.size":8,"axes.titlesize":9,"axes.labelsize":8,"xtick.labelsize":7,
        "ytick.labelsize":7,"legend.fontsize":7,"figure.dpi":300,"savefig.dpi":300,
        "axes.grid":True,"grid.alpha":0.3,"grid.linewidth":0.4,"pdf.fonttype":42,"axes.axisbelow":True})
    cols={"PCA":"#1f3b73","Mahalanobis":"#3a8a5f","Autoencoder":"#7a52a3","Isolation Forest":"#c43b3b"}
    fig,ax=plt.subplots(figsize=(3.4,2.5),constrained_layout=True)
    x=np.arange(len(ENTITIES)); w=0.2
    for i,m in enumerate(methods):
        vals=[np.mean(res[m][e]) for e in ENTITIES]
        ax.bar(x+(i-1.5)*w,vals,w,label=m,color=cols[m],alpha=0.9 if m=="Isolation Forest" else 0.7)
    ax.set_xticks(x); ax.set_xticklabels([e.replace("machine-","m") for e in ENTITIES])
    ax.set_ylabel("Best point-wise $F_1$"); ax.set_ylim(0,1.0)
    ax.set_title("Multivariate detection on SMD (38-dim)")
    ax.legend(loc="upper right",ncol=2,framealpha=0.9,fontsize=6)
    fig.savefig(f"{figdir}/fig5_smd.pdf",bbox_inches="tight"); fig.savefig(f"{figdir}/fig5_smd.png",bbox_inches="tight"); plt.close(fig)
    step("SMD figure written")

if __name__=="__main__": main()
