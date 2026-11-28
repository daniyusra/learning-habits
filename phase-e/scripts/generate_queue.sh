#!/usr/bin/env bash
# Check 1 sampling in small chunks. MatterGen only writes its output when a whole run finishes,
# so each chunk is its own short run that saves its own file. A crash or a laptop sleep loses at most one chunk.
#   chunk k = NB batches x BATCH structures, seed k. Seeds must differ, or every chunk would hold the same structures.
#   default: 64 chunks x 1 batch x 16 = 1,024 structures, about 4-5 min per chunk
# Resumable: a chunk is skipped when its generated_crystals.extxyz exists.
# A failed chunk is logged and skipped. It is NOT retried with a new seed, because that would quietly drop the structures
# that crash the sampler. Report failed chunks with the results.
# Launch detached from the repo root:
#   setsid nohup bash phase-e/scripts/generate_queue.sh &>> phase-e/runs/check1_base/queue.log < /dev/null &
# Progress:  ls phase-e/runs/check1_base/*/generated_crystals.extxyz | wc -l   or   tail phase-e/runs/check1_base/queue.log
set -u
cd "$(dirname "$0")/.."
OUT=runs/check1_base
BATCH=${BATCH:-16}
NB=${NB:-1}
N_CHUNKS=${N_CHUNKS:-64}
mkdir -p $OUT
for k in $(seq 0 $((N_CHUNKS - 1))); do
    d=$OUT/chunk_s$k
    if [[ -f $d/generated_crystals.extxyz ]]; then echo "$(date '+%F %T') skip $d"; continue; fi
    mkdir -p $d
    echo "$(date '+%F %T') start $d"
    if .venv-mattergen/bin/mattergen-generate $d --pretrained-name=mattergen_base --batch_size=$BATCH --num_batches=$NB \
         --seed=$k --record_trajectories=False &> $d/generate.log; then
        echo "$(date '+%F %T') done  $d"
    else
        echo "$(date '+%F %T') FAILED $d (see $d/generate.log)"
    fi
done
echo "$(date '+%F %T') queue finished"
