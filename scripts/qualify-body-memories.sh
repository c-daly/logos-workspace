#!/usr/bin/env bash
# Stationary Gazebo capture followed by a new process with only the memory network.
set -euo pipefail
umask 022

if [[ $# != 7 ]]; then
    echo "Usage: $0 SKALA_REPO SKALA_REF TALOS_REPO TALOS_REF SOPHIA_REPO SOPHIA_REF OUTPUT_DIR" >&2
    exit 2
fi
: "${MIRA_MODEL_ZIP:?Set to the MIRA-Gazebo-static.zip path}"
: "${DUAL_PROBE_ZIP:?Set to the Sophia-dual-embodiment-experiment-20261231.zip path}"
: "${CLISTE_DEPS:?Set to the directory containing the locked Cliste core and codecs}"
: "${FOUNDRY_SRC:?Set to the directory containing the pinned logos_config and logos_observability packages}"
SKALA_IMAGE=${SKALA_IMAGE:-skala/ros2-workstation:jazzy-local}
SOPHIA_IMAGE=${SOPHIA_IMAGE:-sophia231-qual:cpu}
NEO4J_IMAGE=${NEO4J_IMAGE:-neo4j:5.11.0}
script_dir=$(cd "$(dirname "$0")" && pwd)
client="$script_dir/qualify_body_memories.py"
deps=$(realpath -e "$CLISTE_DEPS")
foundry=$(realpath -e "$FOUNDRY_SRC")
[[ -f $client && -d $deps/cliste && -d $foundry/logos_config ]] || {
    echo "Missing client, Cliste package or Foundry sources" >&2
    exit 2
}
timeout --kill-after=1s 2s true
model_hash=e25a9fb11c8ac5dad16a28edd203c29be6e7716ce953b1b4cf3fa671b3e38fba
probe_hash=c7016af5d6f68938c795d67fad409e670c3c4d7aa5f6e29b4a2c9efdf9509144
printf '%s  %s\n' "$model_hash" "$MIRA_MODEL_ZIP" "$probe_hash" "$DUAL_PROBE_ZIP" | sha256sum -c -

skala_ref=$(git -C "$1" rev-parse --verify "$2^{commit}")
talos_ref=$(git -C "$3" rev-parse --verify "$4^{commit}")
sophia_ref=$(git -C "$5" rev-parse --verify "$6^{commit}")
sim_image=$(docker image inspect --format '{{.Id}}' "$SKALA_IMAGE")
client_image=$(docker image inspect --format '{{.Id}}' "$SOPHIA_IMAGE")
db_image=$(docker image inspect --format '{{.Id}}' "$NEO4J_IMAGE")
mkdir "$7"
out=$(realpath "$7")
snapshot=$(mktemp -d "$out/.sources.XXXXXXXXXX")
run=logos-senses-${snapshot##*.}
label="logos.body-memory-run=$run"

cleanup() {
    local status=$? containers networks
    trap - EXIT
    set +e
    for component in skala mira memory; do
        timeout 10s docker logs "$run-$component" >"$out/$component.log" 2>&1
    done
    # Only remove resources created for this invocation, including anonymous volumes.
    timeout 30s docker rm -fv "$run-live" "$run-restored" "$run-skala" "$run-mira" "$run-memory" >/dev/null 2>&1
    timeout 10s docker network rm "$run-sensors" "$run-storage" >/dev/null 2>&1
    if ! containers=$(timeout 5s docker ps -aq --filter "label=$label") ||
       ! networks=$(timeout 5s docker network ls -q --filter "label=$label") ||
       [[ -n $containers || -n $networks ]]; then
        echo "Unable to verify complete cleanup of $run" >&2
        status=1
    fi
    rm -rf -- "$snapshot"
    echo "$status" >"$out/exit-status"
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mkdir "$snapshot"/{skala,talos,sophia,mira}
git -C "$1" archive "$skala_ref" software/skala_sim software/skala_body | tar -x -C "$snapshot/skala"
git -C "$3" archive "$talos_ref" src | tar -x -C "$snapshot/talos"
git -C "$5" archive "$sophia_ref" src | tar -x -C "$snapshot/sophia"
unzip -q "$MIRA_MODEL_ZIP" -d "$snapshot/mira"
# Extract only the ROS measurement provider. Neither the old probe nor its answers run.
unzip -p "$DUAL_PROBE_ZIP" mira_provider.py >"$snapshot/mira/mira_provider.py"
cp "$client" "$snapshot/"
{
    printf 'run %s\nskala %s\ntalos %s\nsophia %s\n' "$run" "$skala_ref" "$talos_ref" "$sophia_ref"
    printf '%s %s\n' "$SKALA_IMAGE" "$sim_image" "$SOPHIA_IMAGE" "$client_image" "$NEO4J_IMAGE" "$db_image"
    printf '%s  %s\n' "$model_hash" MIRA-Gazebo-static.zip "$probe_hash" Sophia-dual-embodiment-experiment-20261231.zip
    (cd "$script_dir" && sha256sum qualify-body-memories.sh)
    (cd "$snapshot" && sha256sum qualify_body_memories.py)
} >"$out/versions.txt"
for directory in "$deps" "$foundry"; do
    (cd "$directory" && find . -type f -name '*.py' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum)
done >"$out/dependencies.sha256"

docker network create --label "$label" --internal "$run-sensors" >/dev/null
docker network create --label "$label" --internal "$run-storage" >/dev/null
password=$(python3 -c 'import secrets; print(secrets.token_hex(16))')
docker run -d --label "$label" --name "$run-memory" --network "$run-storage" --network-alias memory \
    --tmpfs /data:rw,size=1g,mode=1777 --tmpfs /logs:rw,size=32m,mode=1777 \
    -e "NEO4J_AUTH=neo4j/$password" -e NEO4J_server_memory_heap_initial__size=256m \
    -e NEO4J_server_memory_heap_max__size=512m -e NEO4J_server_memory_pagecache_size=128m \
    "$db_image" >/dev/null
sim_args=(--label "$label" --network "$run-sensors" -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
          -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp -e GZ_IP=127.0.0.1
          -e LIBGL_ALWAYS_SOFTWARE=1 -e LP_NUM_THREADS=2)
docker run -d "${sim_args[@]}" --name "$run-skala" --network-alias skala -e ROS_DOMAIN_ID=85 \
    -v "$snapshot/skala/software:/packages:ro" "$sim_image" bash -ec '
        mkdir -p /tmp/bodyws/src
        cp -a /packages/skala_sim /packages/skala_body /tmp/bodyws/src/
        cd /tmp/bodyws
        colcon build --packages-select skala_body skala_sim --symlink-install
        source install/setup.bash
        exec ros2 launch skala_sim gym.launch.py rate:=1 scenario:=doorway \
            port:=18768 operator_bind:=127.0.0.1 body_port:=18821 body_bind:=0.0.0.0 body_id:=Skala
    ' >/dev/null
docker run -d "${sim_args[@]}" --name "$run-mira" --network-alias mira -e ROS_DOMAIN_ID=86 \
    -v "$snapshot/mira:/bench:ro" -v "$snapshot/skala/software/skala_body:/provider:ro" \
    -e GZ_PARTITION="$run-mira" -e GZ_SIM_RESOURCE_PATH=/bench "$sim_image" bash -ec '
        cd /bench
        gz sim -s -r --headless-rendering sensor_bench.sdf &
        ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:=/bench/bridge.yaml &
        export PYTHONPATH="/provider:${PYTHONPATH:-}"
        exec python3 -B -u mira_provider.py
    ' >/dev/null

wait_for() {
    local deadline=$((SECONDS + 120))
    until "$@" >/dev/null 2>&1; do
        if (( SECONDS >= deadline )); then
            echo "Timed out waiting for $1, see $out" >&2
            return 1
        fi
        sleep 1
    done
}
skala_stopped() {
    timeout 5s docker exec "$run-skala" curl -fsS --max-time 3 http://127.0.0.1:18768/api/gym/state |
        python3 -c 'import json, sys
s = json.load(sys.stdin)
print(json.dumps({k:s[k] for k in ("ready", "running", "mode", "time", "last_sequence")}))
sys.exit(not (s["ready"] and not s["running"] and s["mode"] == "stopped" and s["last_sequence"] == 0))'
}
mira_ready() {
    timeout 5s docker logs "$run-mira" 2>&1 | grep -F MIRA_READ_ONLY_READY
}
db_ready() {
    # Resolve NEO4J_AUTH inside the container, keeping it out of the CLI arguments here.
    # shellcheck disable=SC2016
    timeout 12s docker exec "$run-memory" bash -c 'cypher-shell -u neo4j -p "${NEO4J_AUTH#*/}" "RETURN 1"'
}
wait_for skala_stopped
wait_for mira_ready
wait_for db_ready

run_client() {
    local phase=$1
    # Neither client has access to captured evidence, source worlds or the simulator operator.
    docker create --label "$label" --name "$run-$phase" --network "$run-storage" \
        -v "$snapshot/sophia/src:/qualification/sophia:ro" -v "$snapshot/talos/src:/qualification/talos:ro" \
        -v "$deps:/qualification/deps:ro" -v "$foundry:/qualification/foundry:ro" \
        -v "$snapshot/qualify_body_memories.py:/qualification/qualify_body_memories.py:ro" \
        -e PYTHONPATH=/qualification/sophia:/qualification/talos:/qualification/deps:/qualification/foundry \
        -e "NEO4J_PASSWORD=$password" -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 \
        --entrypoint python "$client_image" -B -u /qualification/qualify_body_memories.py "$phase" >/dev/null
    if [[ $phase == live ]]; then
        docker network connect "$run-sensors" "$run-$phase"
    fi
    timeout --kill-after=5s 180s docker start -a "$run-$phase" >"$out/$phase.jsonl" 2>"$out/$phase.stderr"
}
echo "Capturing two stationary bodies for $run"
run_client live
wait_for skala_stopped
skala_stopped >"$out/skala-stop.json"
echo "Restoring the two memories with no sensor network"
run_client restored
python3 -B "$snapshot/qualify_body_memories.py" verify "$out" | tee "$out/verification.json"
