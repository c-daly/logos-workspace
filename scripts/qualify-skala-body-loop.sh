#!/usr/bin/env bash
# Set BODY_CHECK_LIFECYCLE=pause or disconnect to also interrupt a pulse in Gazebo.
# Set BODY_CONTROL_MODE=direct for held track speeds and camera setpoints.
set -euo pipefail

if [[ $# != 7 ]]; then
    echo "Usage: $0 SKALA_REPO SKALA_REF TALOS_REPO TALOS_REF SOPHIA_REPO SOPHIA_REF OUTPUT_DIR" >&2
    exit 2
fi
: "${SKALA_IMAGE:?Select the Skala ROS 2 simulator image}"
: "${SOPHIA_IMAGE:?Select a Sophia runtime image compatible with SOPHIA_REF}"
NEO4J_IMAGE=${NEO4J_IMAGE:-neo4j:5.11.0}
BODY_RUN_TIMEOUT_SECONDS=${BODY_RUN_TIMEOUT_SECONDS:-180}
BODY_CHECK_LIFECYCLE=${BODY_CHECK_LIFECYCLE:-off}
BODY_PULSE_DIRECTION=${BODY_PULSE_DIRECTION:-forward}
BODY_CONTROL_MODE=${BODY_CONTROL_MODE:-pulse}
launch_options=(scenario:=doorway)
case "$BODY_CONTROL_MODE" in
    pulse) ;;
    direct)
        if [[ $BODY_CHECK_LIFECYCLE != off || $BODY_PULSE_DIRECTION != forward ]]; then
            echo "Pulse interventions and reverse-pulse selection require pulse mode" >&2
            exit 2
        fi
        # The doorway wall can halt the body while its tracks continue turning.
        launch_options=(scenario:=open body_mode:=direct)
        ;;
    *) echo "BODY_CONTROL_MODE must be pulse or direct" >&2; exit 2 ;;
esac
case "$BODY_CHECK_LIFECYCLE" in
    off|pause|disconnect) ;;
    *) echo "BODY_CHECK_LIFECYCLE must be off, pause or disconnect" >&2; exit 2 ;;
esac
case "$BODY_PULSE_DIRECTION" in
    forward|reverse) ;;
    *) echo "BODY_PULSE_DIRECTION must be forward or reverse" >&2; exit 2 ;;
esac
script_dir=$(cd "$(dirname "$0")" && pwd)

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
database=$prefix-memory

cleanup() {
    local status=$?
    trap - EXIT
    "$timeout_cmd" 10s docker logs "$sim" >"$output/simulator.log" 2>&1 || true
    "$timeout_cmd" 30s docker rm -fv "$prefix-sophia" "$prefix-restore" \
        "$prefix-interrupt" "$prefix-recover" "$sim" "$database" >/dev/null 2>&1 || true
    "$timeout_cmd" 10s docker network rm "$prefix-agent" "$prefix-storage" >/dev/null 2>&1 || true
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
    for runtime_image in "$SKALA_IMAGE" "$SOPHIA_IMAGE" "$NEO4J_IMAGE"; do
        docker image inspect --format '{{.Id}} {{join .RepoTags ","}}' "$runtime_image"
    done
    if [[ $BODY_CHECK_LIFECYCLE != off ]]; then
        printf 'lifecycle %s %s\n' "$BODY_CHECK_LIFECYCLE" "$BODY_PULSE_DIRECTION"
    fi
    if [[ $BODY_CONTROL_MODE == direct ]]; then
        printf 'control direct\nscenario open\n'
    fi
} >"$output/versions.txt"
mkdir "$snapshot/skala" "$snapshot/talos" "$snapshot/sophia"
git -C "$1" archive "$skala_ref" software/skala_sim software/skala_body | tar -x -C "$snapshot/skala"
git -C "$3" archive "$talos_ref" src | tar -x -C "$snapshot/talos"
git -C "$5" archive "$sophia_ref" src scripts/qualify_body_loop.py | tar -x -C "$snapshot/sophia"

docker network create --internal "$prefix-agent" >/dev/null
docker network create --internal "$prefix-storage" >/dev/null

docker run -d --name "$sim" --network "$prefix-agent" \
    -e ROS_DOMAIN_ID=85 -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
    -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    -v "$snapshot/skala:/snapshot:ro" "$SKALA_IMAGE" bash -ec '
        mkdir -p /tmp/bodyws/src
        cp -a /snapshot/software/skala_sim /snapshot/software/skala_body /tmp/bodyws/src/
        cd /tmp/bodyws
        colcon build --packages-select skala_body skala_sim --symlink-install
        source install/setup.bash
        exec ros2 launch skala_sim gym.launch.py rate:=1 \
            port:=18768 operator_bind:=127.0.0.1 body_port:=18821 body_bind:=0.0.0.0 "$@"
    ' bash "${launch_options[@]}" >/dev/null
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
    "$timeout_cmd" 5s docker exec "$sim" curl --connect-timeout 2 --max-time 3 -fsS "http://127.0.0.1:18768/api/gym/${1:-state}"
}
gym_stopped() {
    local route=state
    if [[ $BODY_CONTROL_MODE == direct ]]; then route=controls; fi
    gym_state "$route" |
        python3 -c 'import json,sys; s=json.load(sys.stdin); sys.exit(not (s["ready"] and s["mode"] == "stopped" and not s["running"]))'
}
wait_for gym_stopped
wait_for "$timeout_cmd" 8s docker exec "$database" cypher-shell -u neo4j -p "$password" 'RETURN 1'

# Verify the operator service accepts loopback requests only. Accessing the
# simulator by its body-network address must not reach the privileged gym API.
"$timeout_cmd" 5s docker exec "$sim" python3 -c '
import json, socket, sys
try:
    with socket.create_connection((sys.argv[1], 18768), timeout=2):
        raise SystemExit("Operator port is reachable on the body network")
except OSError:
    print(json.dumps({"operator_loopback_ready": True, "operator_on_body_network": False}))
' "$sim" >"$output/operator-isolation.json"

create_sophia() {
    local name=$1 life=$2 script=$3
    local interactive=false
    shift 3
    if [[ $script == body_lifecycle_probe.py ]]; then
        interactive=true
    fi
    docker create --interactive="$interactive" --name "$prefix-$name" --network "$prefix-agent" \
        -v "$snapshot/sophia:/qualification/sophia:ro" \
        -v "$snapshot/talos/src:/qualification/talos-src:ro" \
        -e PYTHONPATH=/qualification/sophia/src:/qualification/talos-src \
        -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 \
        -e "NEO4J_PASSWORD=$password" --entrypoint python "$SOPHIA_IMAGE" \
        -u "/qualification/sophia/scripts/$script" \
        --host "$sim" --neo4j-uri "bolt://$database:7687" \
        --life-id "$life" "$@" >/dev/null
    docker network connect "$prefix-storage" "$prefix-$name"
}
run_sophia() {
    local name=$1
    shift
    create_sophia "$name" "$prefix" qualify_body_loop.py "$@"
    "$timeout_cmd" --kill-after=5s "${BODY_RUN_TIMEOUT_SECONDS}s" docker start -a "$prefix-$name" >"$output/$name.jsonl" 2>&1
    wait_for gym_stopped
    gym_state |
        python3 -c 'import json,sys; s=json.load(sys.stdin); print(json.dumps({k:s[k] for k in ("mode","ready","running","last_sequence")}))' >"$output/$name-stop.json"
}

if [[ $BODY_CONTROL_MODE == direct ]]; then
    echo "Measuring held track speeds and camera movement in Gazebo"
    # Only the simulator can read world pose. Its observer never sends data to Sophia.
    "$timeout_cmd" --kill-after=5s "${BODY_RUN_TIMEOUT_SECONDS}s" \
        docker exec -i "$sim" python3 -u - --observe \
        <"$script_dir/check_skala_direct.py" >"$output/trajectory.jsonl" &
    observer=$!
    run_sophia sophia --direct
    wait "$observer"
    run_sophia restore --direct --recall-only
    python3 "$script_dir/check_skala_direct.py" "$output" | tee "$output/direct.json"
    echo "Results saved in $output"
    exit 0
fi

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
if [[ $BODY_CHECK_LIFECYCLE != off ]]; then
    echo "Testing $BODY_CHECK_LIFECYCLE during a $BODY_PULSE_DIRECTION pulse in a separate life"
    # Only the body probe enters the agent containers. The operator runs on the host.
    cp "$script_dir/body_lifecycle_probe.py" "$snapshot/sophia/scripts/"
    for phase in interrupt recover; do
        create_sophia "$phase" "$prefix-lifecycle" body_lifecycle_probe.py \
            --phase "$phase" --direction "$BODY_PULSE_DIRECTION" --fault "$BODY_CHECK_LIFECYCLE"
    done
    "$timeout_cmd" --kill-after=5s "${BODY_RUN_TIMEOUT_SECONDS}s" \
        python3 -u "$script_dir/check_skala_lifecycle.py" "$prefix" "$BODY_CHECK_LIFECYCLE" \
        >"$output/lifecycle.jsonl"
    echo "Verified interrupted motion, durable recall, pose reset and clock reset."
fi
echo "Results saved in $output"
