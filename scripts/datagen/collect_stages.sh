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
#   V3 (footprint spacing + DART noise), from a git worktree:
#   GROUP6_LAYOUT=wide GROUP6_SPACING=footprint GROUP6_PYTHON=../physical-ai26-group6/.venv-sim/Scripts/python.exe \
#   GROUP6_EXTRA_ARGS="--dart_noise_file scripts/datagen/dart/act_v2_base_noise.json --dart_scale 1" \
#     scripts/datagen/collect_stages.sh toyblocks-v3 23 25 3100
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
# GROUP6_PYTHON: interpreter to use (e.g. the main checkout's .venv-sim when running from a git worktree).
PYTHON=${GROUP6_PYTHON:-.venv-sim/Scripts/python.exe}
[ -x "$PYTHON" ] || PYTHON=.venv-sim/bin/python
# Import this checkout's simulator package even when the venv's editable install points to another checkout.
export PYTHONPATH="$REPO_ROOT/packages/simulator/src${PYTHONPATH:+:$PYTHONPATH}"
# Each stage gets its own placeholder HDF5 file: two runners sharing the default one can fail to lock it at start.
mkdir -p logs datasets/group6/_incomplete datasets/_hdf5

# GROUP6_FIRST_STAGE: start at this stage number (default 1), e.g. to split the stages between two runners.
for i in $(seq "${GROUP6_FIRST_STAGE:-1}" "$NUM_STAGES"); do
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
    # GROUP6_RECORD_FAILED=1: also record the failed attempts, into datasets/group6/<NAME>-failed-sNN.
    failed_stage=$(printf "%s-failed-s%02d" "$NAME" "$i")
    failed_dir="datasets/group6/$failed_stage"
    failed_args=""
    [ "${GROUP6_RECORD_FAILED:-0}" = 1 ] && failed_args="--lerobot_failed_repo_id group6/$failed_stage"
    if [ -d "$dir" ]; then
        echo "$(date) $stage was interrupted; moving it to datasets/group6/_incomplete/."
        mv "$dir" "datasets/group6/_incomplete/$stage-$(date +%Y%m%d%H%M%S)"
    fi
    if [ -d "$failed_dir" ]; then
        mv "$failed_dir" "datasets/group6/_incomplete/$failed_stage-$(date +%Y%m%d%H%M%S)"
    fi

    seed=$((SEED_BASE + i))
    echo "$(date) start $stage (layout $GROUP6_LAYOUT, spacing ${GROUP6_SPACING:-center}, $ATTEMPTS attempts, seed $seed, record failed: ${GROUP6_RECORD_FAILED:-0}, extra args: ${GROUP6_EXTRA_ARGS:-none})"
    "$PYTHON" scripts/datagen/generate.py --task HCIS-ToyBlocksCollection-SingleArm-v0 \
        --num_demos "$ATTEMPTS" --seed "$seed" --device cuda --enable_cameras --headless \
        --record --dataset_file "datasets/_hdf5/$stage.hdf5" --use_lerobot_recorder --lerobot_dataset_repo_id "group6/$stage" $failed_args ${GROUP6_EXTRA_ARGS:-} > "$log" 2>&1
    code=$?
    echo "EXIT=$code" >> "$log"
    ok=$(grep -c 'Data Usage.*success' "$log")
    echo "$(date) end $stage: exit $code, $ok/$ATTEMPTS successful"
    if [ "$code" -ne 0 ]; then
        echo "Stage $stage failed; stopping. See $log."
        exit "$code"
    fi
done
echo "$(date) stages ${GROUP6_FIRST_STAGE:-1}-$NUM_STAGES of $NAME finished."
