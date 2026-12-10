#!/usr/bin/env bash
# Group 6: collect toy-blocks demonstrations in stages, one complete LeRobot dataset per stage.
#
# Each stage records ATTEMPTS attempts into datasets/group6/<NAME>-sNN with its own seed (SEED_BASE + NN), so
# stages never repeat layouts. A finished stage is a complete, loadable dataset; stages can later be merged with
# lerobot.datasets.dataset_tools.merge_datasets, and any stage can be dropped.
#
# Re-running the same command skips finished stages (their log ends with EXIT=0). A stage that was interrupted is
# moved to datasets/group6/_incomplete/ and recorded again.
#
# To stop cleanly after the current stage, create the file logs/STOP (it is removed when the runner stops).
#
# Usage (from the repository root, in Git Bash):
#   GROUP6_LAYOUT=official scripts/datagen/collect_stages.sh toyblocks-v2-official 4 25 1100
#   GROUP6_LAYOUT=wide     scripts/datagen/collect_stages.sh toyblocks-v2-wide    24 25 2100
# Arguments: NAME NUM_STAGES ATTEMPTS_PER_STAGE SEED_BASE
set -u

NAME=$1
NUM_STAGES=$2
ATTEMPTS=$3
SEED_BASE=$4

: "${GROUP6_LAYOUT:?set GROUP6_LAYOUT to official or wide}"
REPO_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO_ROOT"
export ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
export HF_LEROBOT_HOME="$REPO_ROOT/datasets"
PYTHON=.venv-sim/Scripts/python.exe
[ -x "$PYTHON" ] || PYTHON=.venv-sim/bin/python
mkdir -p logs datasets/group6/_incomplete

for i in $(seq 1 "$NUM_STAGES"); do
    stage=$(printf "%s-s%02d" "$NAME" "$i")
    log="logs/$stage.log"
    dir="datasets/group6/$stage"

    if [ -f logs/STOP ]; then
        echo "$(date) STOP file found; stopping before $stage."
        rm -f logs/STOP
        exit 0
    fi
    if [ -f "$log" ] && grep -q "^EXIT=0" "$log" && [ -d "$dir" ]; then
        echo "$(date) $stage already finished, skipping."
        continue
    fi
    if [ -d "$dir" ]; then
        echo "$(date) $stage was interrupted; moving it to datasets/group6/_incomplete/."
        mv "$dir" "datasets/group6/_incomplete/$stage-$(date +%Y%m%d%H%M%S)"
    fi

    seed=$((SEED_BASE + i))
    echo "$(date) start $stage (layout $GROUP6_LAYOUT, $ATTEMPTS attempts, seed $seed)"
    "$PYTHON" scripts/datagen/generate.py --task HCIS-ToyBlocksCollection-SingleArm-v0 \
        --num_demos "$ATTEMPTS" --seed "$seed" --device cuda --enable_cameras --headless \
        --record --use_lerobot_recorder --lerobot_dataset_repo_id "group6/$stage" > "$log" 2>&1
    code=$?
    echo "EXIT=$code" >> "$log"
    ok=$(grep -c 'Data Usage.*success' "$log")
    echo "$(date) end $stage: exit $code, $ok/$ATTEMPTS successful"
    if [ "$code" -ne 0 ]; then
        echo "Stage $stage failed; stopping. See $log."
        exit "$code"
    fi
done
echo "$(date) all $NUM_STAGES stages of $NAME finished."
