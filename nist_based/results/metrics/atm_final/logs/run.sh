#!/bin/bash
cd /Users/bartonthomas/Downloads/pri/mestrado-quantum-machine-learning/nist_based
export DATASET_CONFIG=configs/dataset_atm.yaml OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
set -- $1
case "$2" in 10|15) exit 0;; esac
python3 -m experiments.trigger_sweep "$@" > results/metrics/atm_final/logs/job_$1_$2.log 2>&1
