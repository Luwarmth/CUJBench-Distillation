#!/usr/bin/env bash
# Single process per command. A failure must stop the next stage.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export LITELLM_LOCAL_MODEL_COST_MAP=True HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"

: "${WORK:?Export WORK as the absolute private work directory used by opd.prepare}"
[[ "$WORK" == /* ]] || { echo "WORK must be absolute" >&2; exit 2; }
pilot="$WORK/pilot.json"
formal="$WORK/formal.json"
action=${1:-help}

test_cpu() {
    export CUDA_VISIBLE_DEVICES=""
    python -m opd.check "$pilot" --data-only
    python -m unittest discover -s tests -v
    python -m opd.pipeline smoke
    python -m opd.preflight "$pilot" --numerical
    python -m opd.check "$pilot"
}
run_eval() {
    for split in dev healthy; do
        python -m opd.pipeline evaluate --config "$formal" --variant "$1" --split "$split"
    done
}
run_report() {
    step=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["step"])' "$WORK/formal/CURRENT.json")
    dir="$WORK/reports/step-$step"
    mkdir -p "$dir"
    for split in dev healthy; do
        python -m opd.report "$formal" --step "$step" --split "$split" --out "$dir"
    done
}
case "$action" in
    cpu) test_cpu ;;
    gpu)
        python -m opd.hardware "$pilot" --exercise
        for role in teacher student; do
            python -m opd.probe "$pilot" --role "$role" --length "${2:-64}"
        done
        ;;
    pilot)
        if [[ ! -f "$WORK/pilot/CURRENT.json" ]]; then
            python -m opd.pipeline train --config "$pilot" --until 2
        fi
        python -m opd.pipeline train --config "$pilot" --until 4
        ;;
    before) run_eval base ;;
    train)
        case "${2:-}" in
            16|32|51) python -m opd.pipeline train --config "$formal" --until "$2" ;;
            *) echo "Select a cumulative TRAIN count: 16, 32, or 51." >&2; exit 2 ;;
        esac
        ;;
    after) run_eval trained; run_report ;;
    report) run_report ;;
    *) echo "Usage: bash scripts/run.sh cpu | gpu [length] | pilot | before | train 16/32/51 | after | report" >&2; exit 2 ;;
esac
