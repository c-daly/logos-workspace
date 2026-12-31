#!/usr/bin/env bash
# From this directory, with the same unpacked dependencies as the qualification.
set -euo pipefail
src=$(realpath "${SOPHIA_SRC:-../../../../sophia/src}")
deps=$(realpath "${CLISTE_DEPS:?}")
foundry=$(realpath "${FOUNDRY_SRC:?}")
out=${1:?provide a new output directory}
variants=(inline reference)
if [[ ${2:-} == --paired ]]; then variants=(paired); fi
mkdir "$out"
(cd ../run-02 && sha256sum -c SHA256SUMS >/dev/null)
client=$(awk '$1=="sophia231-qual:cpu" {print $2}' ../run-02/versions.txt)
db=$(awk '$1=="neo4j:5.11.0" {print $2}' ../run-02/versions.txt)
name=logos-body-profile-$(python3 -c 'import secrets; print(secrets.token_hex(6))')
password=$(python3 -c 'import secrets; print(secrets.token_hex(16))')
docker network create --internal "$name" >/dev/null
cleanup() {
    docker rm -fv "$name-client" "$name-db" >/dev/null 2>&1 || true
    docker network rm "$name" >/dev/null
}
trap cleanup EXIT
for variant in "${variants[@]}"; do
    docker run -d --name "$name-db" --network "$name" --network-alias memory \
        --tmpfs /data:rw,size=1g,mode=1777 --tmpfs /logs:rw,size=32m,mode=1777 \
        -e "NEO4J_AUTH=neo4j/$password" -e NEO4J_server_memory_heap_initial__size=256m \
        -e NEO4J_server_memory_heap_max__size=512m -e NEO4J_server_memory_pagecache_size=128m \
        "$db" >/dev/null
    for _ in {1..60}; do
        if docker logs "$name-db" 2>&1 | grep -q 'Started\.'; then break; fi
        sleep 1
    done
    for phase in live restored; do
        timeout --kill-after=5s 200s docker run --rm --name "$name-client" --network "$name" \
            -v "$src:/qualification/sophia:ro" -v "$deps:/qualification/deps:ro" \
            -v "$foundry:/qualification/foundry:ro" \
            -v "$PWD/profile_recall.py:/qualification/profile_recall.py:ro" \
            -v "$PWD/../run-02/live.jsonl:/capture.jsonl:ro" \
            -e PYTHONPATH=/qualification/sophia:/qualification/deps:/qualification/foundry \
            -e "NEO4J_PASSWORD=$password" -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 \
            --entrypoint python "$client" -B -u /qualification/profile_recall.py "$variant" "$phase" \
            | tee "$out/$variant-$phase.jsonl"
    done
    docker rm -fv "$name-db" >/dev/null
done
