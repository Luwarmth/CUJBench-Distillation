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
    before) python -m opd.pipeline before --config "$formal" ;;
    study|train)
        target=${2:-51}
        if [[ "$action" == train && -z "${2:-}" ]]; then
            echo "Specify train 16/32/51 or use study for the full schedule." >&2
            exit 2
        fi
        case "$target" in
            16|32|51) python -m opd.pipeline study --config "$formal" --until "$target" ;;
            *) echo "Select a cumulative TRAIN count: 16, 32, or 51." >&2; exit 2 ;;
        esac
        ;;
    after)
        step=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["step"])' "$WORK/formal/CURRENT.json")
        case "$step" in
            8|16) target=$((2*step)) ;;
            26) target=51 ;;
            *) echo "Resume study to a milestone first." >&2; exit 2 ;;
        esac
        python -m opd.pipeline study --config "$formal" --until "$target" ;;
    finalize) python -m opd.pipeline finalize --config "$formal" ;;
    report) python -m opd.results "$formal" ;;
    *) echo "Usage: bash scripts/run.sh cpu | gpu [length] | pilot | before | study [16/32/51] | finalize | report" >&2; exit 2 ;;
esac
