#!/usr/bin/env bash
set -euo pipefail

output=${1:?Usage: render-paper-sparse-clevr.sh /absolute/rendered-directory number-of-pairs}
pair_count=${2:?Provide a number of scene pairs}
mkdir -p "$output/logs"
output=$(cd "$output" && pwd)
kubric=$(cd kubric && pwd)
image=kubricdockerhub/kubruntu@sha256:a4152c8066ffbd7bd303e4ea79c3ce250f190368cb07479fb6763308f165a17f

if command -v docker >/dev/null && docker info >/dev/null 2>&1; then
  runner=(docker run --rm --user "$(id -u):$(id -g)" --env HOME=/tmp
          --env PYTHONPATH=/home/user/kubric --env OMP_NUM_THREADS=2
          --volume "$kubric:/home/user/kubric:ro" --volume "$output:/data"
          --workdir /home/user/kubric "$image")
elif command -v apptainer >/dev/null; then
  runner=(apptainer exec --cleanenv --no-home
          --env HOME=/tmp,PYTHONPATH=/home/user/kubric,PYTHONNOUSERSITE=1,OMP_NUM_THREADS=2
          --bind "$kubric:/home/user/kubric:ro,$output:/data"
          --pwd /home/user/kubric "${OC_CRL_KUBRUNTU_IMAGE:-docker://$image}")
else
  printf >&2 'An accessible Docker daemon or an Apptainer installation is required.\n'
  exit 1
fi

for ((i=0; i<pair_count; i++)); do
  printf -v id '%05d' "$i"
  sample="$output/4/xyclp/$id"
  if [[ -s $sample.pickle && -s ${sample}_1.png && -s ${sample}_2.png ]] &&
    ! cmp -s "${sample}_1.png" "${sample}_2.png"; then
    continue
  fi
  for ((attempt=0; attempt<12; attempt++)); do
    seed=$((1234 + i * 12 + attempt))
    log="$output/logs/$id-$seed.log"
    if timeout 180 "${runner[@]}" python examples/sparse_clevr_worker.py \
      --job-dir /data --resolution 64 --seed "$seed" --sample_filename "$id" \
      --number_of_objects 4 --subdirectory xyclp \
      --properties_list "['x','y','c','l','p']" --fixed_properties_list "['s']" \
      --CLEVR_OBJECTS "['cube']" > "$log" 2>&1; then
      if [[ ! -s $sample.pickle || ! -s ${sample}_1.png || ! -s ${sample}_2.png ]]; then
        printf >&2 'Renderer exited without a complete pair for %s.\n' "$id"
        tail -45 "$log" >&2
        exit 1
      fi
      if cmp -s "${sample}_1.png" "${sample}_2.png"; then
        printf >&2 'Sample %s has identical frames, seed %s.\n' "$id" "$seed"
        continue
      fi
      printf 'Rendered Sparse CLEVR pair %s with seed %s\n' "$id" "$seed"
      break
    fi
    if ! grep -q 'RuntimeError.*Failed to place' "$log"; then
      tail -45 "$log" >&2
      exit 1
    fi
    printf >&2 'Scene placement rejected for pair %s, seed %s.\n' "$id" "$seed"
  done
  if ((attempt == 12)); then
    printf >&2 'Exhausted placement retries for pair %s.\n' "$id"
    exit 1
  fi
done
