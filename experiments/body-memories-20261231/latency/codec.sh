#!/usr/bin/env bash
set -euo pipefail
src=$(realpath "${SOPHIA_SRC:-../../../../sophia/src}")
deps=$(realpath "${CLISTE_DEPS:?}")
foundry=$(realpath "${FOUNDRY_SRC:?}")
(cd ../run-02 && sha256sum -c SHA256SUMS >/dev/null)
client=$(awk '$1=="sophia231-qual:cpu" {print $2}' ../run-02/versions.txt)
docker run --rm --network none --no-healthcheck \
    -v "$src:/qualification/sophia:ro" -v "$deps:/qualification/deps:ro" \
    -v "$foundry:/qualification/foundry:ro" \
    -v "$PWD/profile_positions.py:/qualification/profile_positions.py:ro" \
    -v "$PWD/../run-02/live.jsonl:/capture.jsonl:ro" \
    -e PYTHONPATH=/qualification/sophia:/qualification/deps:/qualification/foundry \
    -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 \
    --entrypoint python "$client" -B -u /qualification/profile_positions.py "$@"
