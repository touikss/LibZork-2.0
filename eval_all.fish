#!/usr/bin/env fish

set -g FAILED

function max_steps_for --argument-names dataset
    switch $dataset
        case 'large-*'
            echo 35
        case small-linear-detailed-novel
            echo 20
        case 'small-*'
            echo 25
    end
end

cd (status dirname)

function eval_one --argument-names run dataset
    set MAX_STEPS (max_steps_for $dataset)
    set adapter checkpoints/$run/final
    if not test -d $adapter
        echo "-- $run: no adapter in $adapter, skipped"
        return
    end

    set prefix results/$dataset/$run"_test"
    if test -f $prefix.metrics.json; or test -f $prefix.jsonl
        set steps unknown
        if test -f $prefix.metrics.json
            set steps (jq -r .settings.max_steps $prefix.metrics.json)
        end
        if test "$steps" = "$MAX_STEPS"
            echo "-- $run on $dataset: already evaluated with $MAX_STEPS steps, skipped"
            return
        end
        set archive results/archives/max-steps-$steps/$dataset
        mkdir -p $archive
        echo "-- $run on $dataset: previous result ($steps steps) moved to $archive/"
        for f in $prefix.metrics.json $prefix.jsonl
            test -f $f; and mv -n $f $archive/
        end
    end

    echo "== $run on $dataset ($MAX_STEPS steps)"
    uv run python src/project/evaluate.py $dataset finetuned --adapter $adapter --run-name $run --max-steps $MAX_STEPS
    or set -ga FAILED "$run on $dataset"
end

set LARGE_RUNS bc-large-1ep-rerun bc-large-1ep-noisy bc-large-1ep
set SMALL_RUNS bc-small-detailed-1ep bc-small-brief-1ep

for dataset in large-linear-brief large-linear-detailed
    for run in $LARGE_RUNS
        eval_one $run $dataset
    end
end

for dataset in small-linear-brief small-linear-detailed
    for run in $LARGE_RUNS
        eval_one $run $dataset
    end
end

for dataset in small-linear-detailed small-linear-brief
    for run in $SMALL_RUNS
        eval_one $run $dataset
    end
end

for dataset in large-linear-brief-novel large-linear-detailed-novel small-linear-brief-novel small-linear-detailed-novel
    for run in $LARGE_RUNS $SMALL_RUNS
        eval_one $run $dataset
    end
end

for dataset in large-linear-detailed large-linear-brief
    for run in $SMALL_RUNS
        eval_one $run $dataset
    end
end

echo
if test (count $FAILED) -gt 0
    echo "Failed evaluations:"
    printf '  %s\n' $FAILED
else
    echo "All evaluations done."
end
