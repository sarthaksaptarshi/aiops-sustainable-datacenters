# AIOps for Sustainable Data Centers

Reproducible code for the IEEE SusTech paper *"AIOps for Sustainable Data Centers:
Detecting Energy-Waste and Thermal Anomalies in Server Telemetry Before Efficiency
Loss or Failure."*

The paper reframes predictive fault detection as a **sustainability instrument**: the
same telemetry anomalies that precede failures also mark energy waste, and a
**detector-agnostic accounting layer** converts detection lead-time into avoided
kilowatt-hours and CO2-equivalent. A windowed **Isolation Forest** is adopted after an
honest comparison across eight NAB streams (five seeds, strict no-point-adjust metrics,
budget ablation, Wilcoxon test), and a multivariate **SMD** study confirms the framework
generalizes to 38-dimensional telemetry.

## Contents
```
scripts/pipeline2.py      Main study: 8 NAB streams, 5 seeds, Matrix Profile, ablation, energy/carbon
scripts/pipeline_smd.py   Multivariate case study on SMD (38-dim, train-on-normal)
scripts/pipeline.py       Original 2-stream pipeline (superseded by pipeline2.py)
scripts/build_notebook2.py Builds the Kaggle notebook from pipeline2.py
notebook/                 Kaggle-ready reproducibility notebook
paper/                    LaTeX source (main.tex, refs.bib) + vector figures
REPRODUCIBILITY.md        Full reproducibility checklist
download_data.sh          Fetches the open datasets (not redistributed here)
```

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash download_data.sh                 # fetches NAB + SMD into ./data
python scripts/pipeline2.py   out figs      # main NAB study  (~80 s, 1 CPU core)
python scripts/pipeline_smd.py out figs      # multivariate SMD study (~30 s)
```
Outputs (metrics JSON, CSV tables, 300-dpi + vector figures) are written to `out/` and `figs/`.
The pipeline is deterministic (fixed seeds), single-CPU, and needs no GPU.

## Datasets (open, fetched by `download_data.sh`, not bundled)
- **NAB** — Numenta Anomaly Benchmark, AGPL-3.0, https://github.com/numenta/NAB
- **SMD** — Server Machine Dataset, MIT, https://github.com/NetManAIOps/OmniAnomaly

## Reproducing the paper figures
`pipeline2.py` emits `fig1`–`fig4` and `pipeline_smd.py` emits `fig5` (PDF + PNG), which are
the figures in `paper/`. Rebuild the PDF with `pdflatex main.tex` inside `paper/` (needs the
IEEEtran class).

## License
Code: **MIT** (see `LICENSE`). The datasets retain their own licenses (NAB: AGPL-3.0, SMD: MIT).

## Citation
See `CITATION.cff`. All energy/carbon figures are illustrative and scale linearly with fleet
size, carbon intensity, and the server power span (see the paper's Threats to Validity).
