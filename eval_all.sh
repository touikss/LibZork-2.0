#!/bin/bash
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

PY=${PY:-.venv/bin/python}
export PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
RESULT_ROOTS="results checkpoints/night/results checkpoints/pilots/results"
CHECKPOINT_ROOTS="checkpoints checkpoints/night/checkpoints checkpoints/pilots"
LOGS=logs/eval

DATASETS="
large-linear-brief
large-subquests-brief
large-subquests-detailed
large-linear-detailed
large-linear-brief-novel
small-linear-brief
small-linear-brief-novel
small-linear-detailed
small-linear-detailed-novel
large-linear-detailed-novel
"

# Slides and viewer first (most recent first, random last), then all the other models (base last: 0 % everywhere).
MODELS="
bc-all-6ep+dagger-progress-2it
bc-all-6ep+dagger-20it
bc-all-6ep
bc-large+sub-6ep
bc-large-6ep
random
"

EXTRA_MODELS="
bc-all-6ep-epoch3
bc-large+sub+extra1-6ep-s43
bc-large+sub+extra1-6ep
bc-large+sub-6ep-s43
bc-large-6ep+rl-progress-large-brief-30it
bc-large-10ep
bc-large+small-6ep
bc-large-6ep-s43
bc-large-3ep-s43
bc-large-3ep
bc-explorer-3ep
bc-explorer+detailed-1ep
bc-large-1ep+rl-progress-large-brief-70it+dagger-5it
bc-large-1ep+rl-progress-large-brief-70it
bc-large-1ep+rl-win-large-brief-30it
bc-large-1ep+rl-win-small-brief-50it
bc-large-1ep-rerun
bc-large-1ep-noisy
bc-small-detailed-1ep
bc-large-1ep
bc-small-brief-1ep
base
"

max_steps() {
  case $1 in
    small-linear-detailed-novel) echo 20 ;;
    small-*) echo 25 ;;
    *) echo 35 ;;
  esac
}

splits() {
  if [ "$1" = large-linear-brief ]; then echo "test val"; else echo test; fi
}

adapter() {
  local path
  case $1 in
    bc-all-6ep-epoch3) path=bc-all-6ep/checkpoint-1860 ;;
    bc-large-1ep+rl-win-large-brief-30it) path=bc-large-1ep+rl-win-large-brief-30it/iteration-0030 ;;
    bc-all-6ep+dagger-progress-2it) path=bc-all-6ep+dagger-progress-2it/iteration-0002 ;;
    bc-large-1ep+rl-progress-large-brief-70it+dagger-5it) path=bc-large-1ep+rl-progress-large-brief-70it+dagger-5it/iteration-0005 ;;
    *) path=$1/final ;;
  esac
  if [ -f "models/$1/adapter_model.safetensors" ]; then echo "models/$1"; return; fi
  for root in $CHECKPOINT_ROOTS; do
    if [ -f "$root/$path/adapter_model.safetensors" ]; then echo "$root/$path"; return; fi
  done
}

evaluated() {
  local metrics steps
  for root in $RESULT_ROOTS; do
    metrics=$root/$2/$1_$3.metrics.json
    [ -f "$metrics" ] || [ -f "$root/$2/$1_$3.jsonl" ] || continue
    steps=$(grep -o '"max_steps": [0-9]*' "$metrics" 2>/dev/null | grep -o '[0-9]*$')
    [ "$steps" = "$(max_steps "$2")" ] && return 0
    echo "-- $1 on $2/$3 was evaluated with ${steps:-unknown} moves instead of $(max_steps "$2"):" \
         "moved to $root/archives/max-steps-${steps:-unknown}/$2/"
    if [ -z "$DRY_RUN" ]; then
      mkdir -p "$root/archives/max-steps-${steps:-unknown}/$2"
      mv -n "$root/$2/$1_$3".* "$root/archives/max-steps-${steps:-unknown}/$2/"
      [ -e "$root/$2/$1_$3.jsonl" ] && { echo "   could not move it, skipped"; return 0; }
    fi
    return 1
  done
  return 1
}

progress() {
  local log=$1 total=$2 width=30 n filled start=$SECONDS
  local full=$(printf '%*s' "$width" '' | tr ' ' '#') empty=$(printf '%*s' "$width" '' | tr ' ' '.')
  while :; do
    n=$(grep -c '^[0-9]\+/[0-9]\+ ' "$log" 2>/dev/null)
    n=${n:-0}
    filled=$((total > 0 ? n * width / total : 0))
    printf '\r   [%s%s] %d/%d  %dm%02ds' "${full:0:filled}" "${empty:0:width-filled}" "$n" "$total" \
           $(((SECONDS - start) / 60)) $(((SECONDS - start) % 60))
    sleep 2
  done
}

stop_progress() {
  [ -n "$monitor" ] || return 0
  kill "$monitor" 2>/dev/null
  wait "$monitor" 2>/dev/null
  monitor=
  printf '\r\033[K'
}

monitor=
trap stop_progress EXIT

# With arguments, only these models, each one on every dataset before the next one:
#   ./eval_all.sh random bc-all-6ep bc-all-6ep+dagger-progress-2it
if [ $# -gt 0 ]; then groups=("$@"); else groups=("$MODELS" "$EXTRA_MODELS"); fi

ran=0 skipped=0 failed=0 missing=0
for models in "${groups[@]}"; do
  for dataset in $DATASETS; do
    if [ ! -d "data/$dataset/test" ]; then
      echo "-- $dataset: no games in data/$dataset/test, skipped"
      continue
    fi
    for model in $models; do
      for split in $(splits "$dataset"); do
        if evaluated "$model" "$dataset" "$split"; then
          skipped=$((skipped + 1))
          continue
        fi
        case $model in
          random | base)
            command=("$PY" src/project/evaluate.py "$dataset" "$model" --split "$split" --max-steps "$(max_steps "$dataset")" --batch-size 64) ;;
          *)
            path=$(adapter "$model")
            if [ -z "$path" ]; then
              echo "-- $model: no adapter found, skipped"
              missing=$((missing + 1))
              continue
            fi
            command=("$PY" src/project/evaluate.py "$dataset" finetuned --adapter "$path" --run-name "$model"
                     --split "$split" --max-steps "$(max_steps "$dataset")" --batch-size 64) ;;
        esac
        log=$LOGS/$dataset/${model}_$split.log
        echo "$(date +%T) $model on $dataset/$split"
        if [ -n "$DRY_RUN" ]; then
          echo "   ${command[*]}"
          continue
        fi
        mkdir -p "$(dirname "$log")"
        : > "$log"
        if [ -t 1 ]; then
          progress "$log" "$(ls "data/$dataset/$split"/*.z8 | wc -l)" &
          monitor=$!
        fi
        "${command[@]}" > "$log" 2>&1
        status=$?
        stop_progress
        if [ "$status" -eq 0 ]; then
          ran=$((ran + 1))
          grep -m1 '"completion_rate"' "$log" | sed 's/^ */   /'
        else
          failed=$((failed + 1))
          echo "   FAILED, see $log"
        fi
      done
    done
  done
done

echo "evaluated: $ran, already done: $skipped, failed: $failed, adapter missing: $missing"
[ "$failed" -eq 0 ]
