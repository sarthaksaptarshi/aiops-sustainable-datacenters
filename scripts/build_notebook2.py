#!/usr/bin/env python3
"""Build the R1 Kaggle notebook from pipeline2.py (8-stream expanded evaluation)."""
import nbformat as nbf, re
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

src = open("/home/claude/sustech/scripts/pipeline2.py").read()
# strip shebang/module docstring and the __main__ guard + sys.argv usage
src = re.sub(r'^#!.*\n', '', src)
src = re.sub(r'^""".*?"""\n', '', src, count=1, flags=re.DOTALL)
src = src.replace('import sys, os, json', 'import os, json')
src = src.replace('    outdir,figdir=sys.argv[1:3]; os.makedirs',
                  '    outdir,figdir=OUTDIR,FIGDIR; os.makedirs')
src = src.replace('if __name__=="__main__": main()', '')

# Kaggle-aware data resolver: replace the hardcoded LBL + STREAMS paths block
kaggle_resolver = '''import glob
def _find(fname):
    for base in ("/kaggle/input",".","data","data/nab"):
        h=glob.glob(f"{base}/**/{fname}",recursive=True)
        if h: return h[0]
    return fname
OUTDIR="/kaggle/working" if os.path.isdir("/kaggle/working") else "out2"
FIGDIR=OUTDIR
LBL=_find("combined_windows.json")
_FILES={
 "machine_temp":"machine_temperature_system_failure.csv",
 "ambient_temp":"ambient_temperature_system_failure.csv",
 "cpu_asg":"cpu_utilization_asg_misconfiguration.csv",
 "ec2_cpu_5f5533":"ec2_cpu_utilization_5f5533.csv",
 "ec2_cpu_825cc2":"ec2_cpu_utilization_825cc2.csv",
 "rds_cpu_cc0c53":"rds_cpu_utilization_cc0c53.csv",
 "ec2_net_257a54":"ec2_network_in_257a54.csv",
 "ec2_latency":"ec2_request_latency_system_failure.csv"}
_KEYS={
 "machine_temp":"realKnownCause/machine_temperature_system_failure.csv",
 "ambient_temp":"realKnownCause/ambient_temperature_system_failure.csv",
 "cpu_asg":"realKnownCause/cpu_utilization_asg_misconfiguration.csv",
 "ec2_cpu_5f5533":"realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv",
 "ec2_cpu_825cc2":"realAWSCloudwatch/ec2_cpu_utilization_825cc2.csv",
 "rds_cpu_cc0c53":"realAWSCloudwatch/rds_cpu_utilization_cc0c53.csv",
 "ec2_net_257a54":"realAWSCloudwatch/ec2_network_in_257a54.csv",
 "ec2_latency":"realKnownCause/ec2_request_latency_system_failure.csv"}
_FAM={"machine_temp":"thermal","ambient_temp":"thermal","cpu_asg":"compute",
 "ec2_cpu_5f5533":"compute","ec2_cpu_825cc2":"compute","rds_cpu_cc0c53":"compute",
 "ec2_net_257a54":"io","ec2_latency":"latency"}
STREAMS=[(n,_find(_FILES[n]),_KEYS[n],_FAM[n]) for n in _FILES]
'''
# remove the original LBL=... and STREAMS=[...] literal block
src = re.sub(r'LBL="data/nab_labels.json"\nSTREAMS=\[.*?\n\]\n', '', src, flags=re.DOTALL)
# place resolver right before def main
src = src.replace('def main():', kaggle_resolver + '\ndef main():')
# the load_series etc. use CADENCE etc defined above -> fine. Append the call.
src = src + '\nmain()\n'

nb = new_notebook()
nb.cells = [
 new_markdown_cell(
"""# AIOps for Sustainable Data Centers — Reproducible Evaluation (R1)

Expanded evaluation for the IEEE SusTech revision. Reproduces every figure, table value,
and the energy/carbon estimates in the paper.

**Data (open-licensed).** Numenta Anomaly Benchmark (NAB) — Kaggle slug `boltzmannbrain/nab`
(repository license **AGPL-3.0**; publicly redistributable). Eight univariate server-telemetry
streams across four anomaly families (thermal, compute, I/O, latency), 16 labeled events.

> **Attach the data:** *Add Input* → search **NAB** (`boltzmannbrain/nab`) → Add. The notebook
> globs `/kaggle/input` for each stream and for `labels/combined_windows.json`.

**What it runs.** Five unsupervised detectors (Static 3σ, EWMA, Matrix Profile, compact
autoencoder, Isolation Forest) plus two ablation variants (IF+persistence, two-view fusion),
over **5 seeds**, at **1/3/5% alarm budgets**, with strict point-wise metrics (no point-adjust),
worst-case F1, a paired Wilcoxon test, and the energy/carbon accounting layer. **CPU-only,
deterministic, ≈80 s, ≈0.5 GB RAM.** Outputs land in `/kaggle/working`
(`metrics_r1.json`, `main_table_r1.csv`, vector + raster figures)."""),
 new_code_cell("# Minimal install (STUMPY for the Matrix Profile baseline; others are preinstalled)\n"
               "import importlib.util,subprocess,sys\n"
               "if importlib.util.find_spec('stumpy') is None:\n"
               "    subprocess.run([sys.executable,'-m','pip','install','-q','stumpy'])\n"
               "print('deps ready')"),
 new_code_cell(src),
 new_markdown_cell(
"""## Reproducibility checklist (R1)
| Item | Value |
|---|---|
| Datasets | NAB `boltzmannbrain/nab` — 8 univariate server streams, 16 labeled events, 4 families |
| License | AGPL-3.0 (open, redistributable) |
| Detectors | Static 3σ, EWMA, Matrix Profile (STUMPY), autoencoder (MLP 24-8-24), Isolation Forest (adopted); +persistence / +fusion ablations |
| Seeds | {42, 7, 13, 101, 2024} → macro-F1 mean ± std |
| Protocol | strict point-wise P/R/F1, **no point-adjust**; budgets 1/3/5%; worst-case F1; Wilcoxon (fusion vs IF) |
| Window / stride | 36 (3 h) / 6 (30 min) |
| Power model (illustrative) | P_idle=150 W, P_peak=350 W, N=100; CI=400 gCO₂e/kWh |
| Compute | single CPU core; ≈0.5 GB RAM; ≈80 s |
| Outputs | `metrics_r1.json`, `main_table_r1.csv`, `fig1..fig4` (PDF + PNG) |

All kWh / kgCO₂e values are **illustrative** (scale linearly with N, CI, and the power span);
ρ in Eq. (6) is an upper bound on actionability (see Threats to Validity)."""),
]
nb.metadata = {"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
               "language_info":{"name":"python","version":"3.10"}}
nbf.write(nb, "/home/claude/sustech/notebook/aiops_sustainable_dc.ipynb")
print("R1 notebook written:", len(nb.cells), "cells")
