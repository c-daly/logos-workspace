#!/usr/bin/env bash
# Run the first body-effect experiment with selected, committed service versions.
set -euo pipefail

if [[ $# != 7 ]]; then
    echo "Usage: $0 SKALA_REPO SKALA_REF TALOS_REPO TALOS_REF SOPHIA_REPO SOPHIA_REF OUTPUT_DIR" >&2
    exit 2
fi
: "${SKALA_IMAGE:?Select the Skala ROS 2 simulator image}"
: "${TALOS_IMAGE:?Select a Talos runtime image compatible with TALOS_REF}"
: "${SOPHIA_IMAGE:?Select a Sophia runtime image compatible with SOPHIA_REF}"
NEO4J_IMAGE=${NEO4J_IMAGE:-neo4j:5.11.0}
BODY_RUN_TIMEOUT_SECONDS=${BODY_RUN_TIMEOUT_SECONDS:-180}

# Validate the deadline tool before acquiring any simulator resources.
if ! timeout_cmd=$(command -v timeout || command -v gtimeout) ||
    ! "$timeout_cmd" --kill-after=1s 2s true; then
    echo "GNU coreutils timeout (or gtimeout) is required" >&2
    exit 2
fi

mkdir "$7"
output=$(realpath "$7")
snapshot=$(mktemp -d /tmp/logos-body.XXXXXXXX)
prefix=logos-body-${snapshot##*.}
password=$(python3 -c 'import secrets; print(secrets.token_hex(16))')
sim=$prefix-sim
gateway=$prefix-talos
database=$prefix-memory

cleanup() {
    local status=$?
    trap - EXIT
    "$timeout_cmd" 10s docker logs "$sim" >"$output/simulator.log" 2>&1 || true
    "$timeout_cmd" 10s docker logs "$gateway" >"$output/gateway.log" 2>&1 || true
    "$timeout_cmd" 30s docker rm -fv "$prefix-sophia" "$prefix-restore" "$gateway" "$sim" "$database" >/dev/null 2>&1 || true
    "$timeout_cmd" 10s docker network rm "$prefix-backend" "$prefix-agent" "$prefix-storage" >/dev/null 2>&1 || true
    local containers networks
    if ! containers=$("$timeout_cmd" 5s docker ps -a --filter "name=$prefix-" --format '{{.Names}}') ||
        ! networks=$("$timeout_cmd" 5s docker network ls --filter "name=$prefix-" --format '{{.Name}}') ||
        [[ -n $containers || -n $networks ]]; then
        echo "Unable to verify complete cleanup of $prefix" >&2
        if (( status == 0 )); then
            status=1
        fi
    fi
    rm -rf "$snapshot"
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Keep the selected commits and image identities with the measurements.
skala_ref=$(git -C "$1" rev-parse "$2^{commit}")
talos_ref=$(git -C "$3" rev-parse "$4^{commit}")
sophia_ref=$(git -C "$5" rev-parse "$6^{commit}")
{
    printf 'skala %s\ntalos %s\nsophia %s\n' "$skala_ref" "$talos_ref" "$sophia_ref"
    for runtime_image in "$SKALA_IMAGE" "$TALOS_IMAGE" "$SOPHIA_IMAGE" "$NEO4J_IMAGE"; do
        docker image inspect --format '{{.Id}} {{join .RepoTags ","}}' "$runtime_image"
    done
} >"$output/versions.txt"
mkdir "$snapshot/skala" "$snapshot/talos" "$snapshot/sophia"
git -C "$1" archive "$skala_ref" software/skala_sim | tar -x -C "$snapshot/skala"
git -C "$3" archive "$talos_ref" src | tar -x -C "$snapshot/talos"
git -C "$5" archive "$sophia_ref" src scripts/qualify_body_loop.py | tar -x -C "$snapshot/sophia"

docker network create --internal "$prefix-backend" >/dev/null
docker network create --internal "$prefix-agent" >/dev/null
docker network create --internal "$prefix-storage" >/dev/null

docker run -d --name "$sim" --network "$prefix-backend" \
    -e ROS_DOMAIN_ID=85 -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
    -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    -v "$snapshot/skala:/snapshot:ro" "$SKALA_IMAGE" bash -ec '
        mkdir -p /tmp/bodyws/src
        cp -a /snapshot/software/skala_sim /tmp/bodyws/src/
        cd /tmp/bodyws
        colcon build --packages-select skala_sim --symlink-install
        source install/setup.bash
        exec ros2 launch skala_sim gym.launch.py rate:=1 scenario:=doorway port:=18768
    ' >/dev/null
docker run -d --name "$database" --network "$prefix-storage" \
    -e "NEO4J_AUTH=neo4j/$password" \
    -e NEO4J_server_memory_heap_initial__size=256m \
    -e NEO4J_server_memory_heap_max__size=512m \
    -e NEO4J_server_memory_pagecache_size=256m "$NEO4J_IMAGE" >/dev/null

wait_for() {
    local deadline=$((SECONDS + 120))
    until "$@" >/dev/null 2>&1; do
        if (( SECONDS >= deadline )); then
            echo "Isolated service failed to become ready" >&2
            return 1
        fi
        sleep 1
    done
}
gym_state() {
    "$timeout_cmd" 5s docker exec "$sim" curl --connect-timeout 2 --max-time 3 -fsS http://127.0.0.1:18768/api/gym/state
}
gym_stopped() {
    gym_state |
        python3 -c 'import json,sys; s=json.load(sys.stdin); sys.exit(not (s["ready"] and s["mode"] == "stopped" and not s["running"]))'
}
wait_for gym_stopped
wait_for "$timeout_cmd" 8s docker exec "$database" cypher-shell -u neo4j -p "$password" 'RETURN 1'

docker create --name "$gateway" --network "$prefix-backend" \
    -v "$snapshot/talos/src:/qualification/talos-src:ro" \
    -v "$snapshot/skala:/snapshot:ro" -e PYTHONPATH=/qualification/talos-src \
    --entrypoint python "$TALOS_IMAGE" -m talos.embodiment.skala_gateway \
    --gym "http://$sim:18768" \
    --parameters /snapshot/software/skala_sim/config/parameters.json \
    --geometry /snapshot/software/skala_sim/models/skala/geometry.json \
    --bind 0.0.0.0 >/dev/null
docker network connect "$prefix-agent" "$gateway"
docker start "$gateway" >/dev/null

run_sophia() {
    local name=$1
    shift
    docker create --name "$prefix-$name" --network "$prefix-agent" \
        -v "$snapshot/sophia:/qualification/sophia:ro" \
        -v "$snapshot/talos/src:/qualification/talos-src:ro" \
        -e PYTHONPATH=/qualification/sophia/src:/qualification/talos-src \
        -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 \
        -e "NEO4J_PASSWORD=$password" --entrypoint python "$SOPHIA_IMAGE" \
        -u /qualification/sophia/scripts/qualify_body_loop.py \
        --host "$gateway" --neo4j-uri "bolt://$database:7687" \
        --life-id "$prefix" "$@" >/dev/null
    docker network connect "$prefix-storage" "$prefix-$name"
    "$timeout_cmd" --kill-after=5s "${BODY_RUN_TIMEOUT_SECONDS}s" docker start -a "$prefix-$name" >"$output/$name.jsonl" 2>&1
    wait_for gym_stopped
    gym_state |
        python3 -c 'import json,sys; s=json.load(sys.stdin); print(json.dumps({k:s[k] for k in ("mode","ready","running","last_sequence")}))' >"$output/$name-stop.json"
}

echo "Running the bounded body-effect experiment"
run_sophia sophia
echo "Restoring Sophia's experience in a separate process"
run_sophia restore --recall-only
python3 - "$output" <<'PY'
import json
import math
from pathlib import Path
from statistics import mean
import sys

directory = Path(sys.argv[1])

def records(name):
    return [
        json.loads(line) for line in (directory / (name + ".jsonl")).read_text().splitlines()
        if line.startswith('{"kind":')
    ]

original = records("sophia")
restored = records("restore")
outcomes = [r["value"] for r in original if r["kind"] in ("exploration", "held_out_action")]
predictions = next(r["value"] for r in restored if r["kind"] == "restored_predictions")
assert len(outcomes) == 6 and all(r["status"] == "observed" for r in outcomes)
assert len(predictions) == 2
for prediction in predictions:
    matching = [r for r in outcomes if r["event_id"] in prediction["events"]]
    assert len(matching) == 3 and len(prediction["events"]) == 3
    assert all(r["command"] == matching[0]["command"] for r in matching)
    assert math.isclose(prediction["effect"], mean(r["effect"] for r in matching))
assert set().union(*(set(p["events"]) for p in predictions)) == {r["event_id"] for r in outcomes}
assert not any(r["kind"] in ("exploration", "held_out_action") for r in restored)
initial_session = next(r["value"]["entity_id"] for r in original if r["kind"] == "interface")
restored_session = next(r["value"]["entity_id"] for r in restored if r["kind"] == "interface")
assert initial_session != restored_session
for name, count in (("sophia", 6), ("restore", 0)):
    stop = json.loads((directory / (name + "-stop.json")).read_text())
    assert stop["mode"] == "stopped" and not stop["running"] and stop["last_sequence"] == count
print("Verified six guarded simulated action results, two distinct sessions, and exact restored event IDs.")
PY
echo "Results saved in $output"
