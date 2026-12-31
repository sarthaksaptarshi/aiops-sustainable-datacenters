#!/usr/bin/env bash
# Fetch the open third-party datasets used by this project into the paths the
# scripts expect. Datasets are NOT redistributed in this repository; this script
# downloads them from their original sources.
#   - NAB  (Numenta Anomaly Benchmark)  : AGPL-3.0, github.com/numenta/NAB
#   - SMD  (Server Machine Dataset)      : MIT,      github.com/NetManAIOps/OmniAnomaly
set -euo pipefail
NAB="https://raw.githubusercontent.com/numenta/NAB/master"
SMD="https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset"
mkdir -p data/nab data/smd/train data/smd/test data/smd/test_label

echo "== NAB labels =="
curl -fsSL "$NAB/labels/combined_windows.json" -o data/nab_labels.json

echo "== NAB univariate streams (8) =="
curl -fsSL "$NAB/data/realKnownCause/machine_temperature_system_failure.csv" -o data/nab_machine_temp.csv
curl -fsSL "$NAB/data/realKnownCause/cpu_utilization_asg_misconfiguration.csv" -o data/nab_cpu_asg.csv
curl -fsSL "$NAB/data/realKnownCause/ambient_temperature_system_failure.csv"  -o data/nab/ambient_temp.csv
curl -fsSL "$NAB/data/realKnownCause/ec2_request_latency_system_failure.csv"  -o data/nab/ec2_latency.csv
curl -fsSL "$NAB/data/realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv"       -o data/nab/ec2_cpu_5f5533.csv
curl -fsSL "$NAB/data/realAWSCloudwatch/ec2_cpu_utilization_825cc2.csv"       -o data/nab/ec2_cpu_825cc2.csv
curl -fsSL "$NAB/data/realAWSCloudwatch/rds_cpu_utilization_cc0c53.csv"       -o data/nab/rds_cpu_cc0c53.csv
curl -fsSL "$NAB/data/realAWSCloudwatch/ec2_network_in_257a54.csv"            -o data/nab/ec2_net_257a54.csv

echo "== SMD entities (4) =="
for e in machine-1-1 machine-2-1 machine-3-2 machine-1-6; do
  for sub in train test test_label; do
    curl -fsSL "$SMD/$sub/$e.txt" -o "data/smd/$sub/$e.txt"
  done
done

echo "Done. Run:  python scripts/pipeline2.py out figs   &&   python scripts/pipeline_smd.py out figs"
