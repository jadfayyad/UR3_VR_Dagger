#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Read only the two literal device assignments; never execute the config as shell.
if [[ -f config/cameras.env ]]; then
  while IFS='=' read -r key value; do
    case "$key" in
      WRIST_DEVICE) export WRIST_DEVICE="${WRIST_DEVICE:-$value}" ;;
      EXTERNAL_DEVICE) export EXTERNAL_DEVICE="${EXTERNAL_DEVICE:-$value}" ;;
    esac
  done < config/cameras.env
fi
export LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)"
# The device group is numeric inside the container too.
if [[ -e "${WRIST_DEVICE:-/dev/video1}" ]]; then
  export VIDEO_GID="$(stat -c %g "${WRIST_DEVICE:-/dev/video1}")"
fi
mkdir -p data/bags_clean_table
compose=(docker compose -f compose.capture.yaml)
# Use the running backend's ROS settings when the caller has not overridden them.
# Inspect only ROS fields; never source another project's .env as shell code.
case "${1:-help}" in
  cameras|record|check|buttons|dagger-buttons|policy-bridge|policy-bridge-execute|dagger-bridge|dagger-record|trace|trace-start)
    if backend_json=$(docker inspect "${TELEOP_CONTAINER:-ur3-vr-teleoperation-teleop-1}" --format '{{json .Config.Env}}' 2>/dev/null); then
      read -r backend_domain backend_local < <(python3 -c '
import json, sys
env = dict(item.split("=", 1) for item in json.load(sys.stdin))
print(env.get("ROS_DOMAIN_ID", "0"), env.get("ROS_LOCALHOST_ONLY", "0"))
' <<< "$backend_json")
      export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-$backend_domain}"
      export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-$backend_local}"
    fi
    echo "Capture ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-11} ROS_LOCALHOST_ONLY=${ROS_LOCALHOST_ONLY:-1}"
    ;;
esac
# Do not stop an active recording implicitly when changing B's destination.
require_other_buttons_stopped() {
  local other_service="$1"
  if [[ -n "$("${compose[@]}" --profile dagger ps --status running --quiet "$other_service")" ]]; then
    echo "B is already handled by $other_service. Finish the episode and stop that service first." >&2
    exit 1
  fi
}
case "${1:-help}" in
  build) "${compose[@]}" build ;;
  cameras)
    for device in "${WRIST_DEVICE:-/dev/video1}" "${EXTERNAL_DEVICE:-/dev/video3}"; do
      if [[ ! -c "$device" ]]; then
        echo "Camera device not found: $device. Check config/cameras.env or WRIST_DEVICE/EXTERNAL_DEVICE." >&2
        exit 1
      fi
    done
    "${compose[@]}" up -d cameras
    ;;
  logs) "${compose[@]}" logs -f cameras ;;
  record) shift; "${compose[@]}" run --rm --no-deps recorder "$@" ;;
  dagger-bridge) "${compose[@]}" --profile dagger up -d --no-deps dagger_bridge ;;
  dagger-logs) "${compose[@]}" --profile dagger logs -f dagger_bridge ;;
  dagger-stop) "${compose[@]}" --profile dagger stop dagger_bridge ;;
  dagger-record)
    shift; "${compose[@]}" run --rm --no-deps recorder --dagger --output-root /data/bags_dagger "$@"
    ;;
  buttons)
    require_other_buttons_stopped dagger_button_recorder
    "${compose[@]}" up -d button_recorder
    ;;
  dagger-buttons)
    require_other_buttons_stopped button_recorder
    "${compose[@]}" --profile dagger up -d --no-deps dagger_button_recorder
    ;;
  dagger-button-logs) "${compose[@]}" --profile dagger logs -f dagger_button_recorder ;;
  dagger-buttons-stop) "${compose[@]}" --profile dagger stop dagger_button_recorder ;;
  button-logs) "${compose[@]}" logs -f button_recorder ;;
  buttons-stop) "${compose[@]}" stop button_recorder ;;
  policy-bridge)
    "${compose[@]}" --profile execute stop policy_bridge_execute
    "${compose[@]}" up -d policy_bridge
    ;;
  policy-bridge-execute)
    "${compose[@]}" stop policy_bridge
    "${compose[@]}" --profile execute up -d policy_bridge_execute
    ;;
  trace)
    shift; "${compose[@]}" run --rm --no-deps --entrypoint /ros_entrypoint.sh recorder python3 /work/scripts/policy_trace.py record "$@"
    ;;
  trace-start)
    shift; "${compose[@]}" run -d --rm --no-deps --name vr-dagger-policy-trace --entrypoint /ros_entrypoint.sh recorder python3 /work/scripts/policy_trace.py record "$@"
    ;;
  trace-stop) docker stop --time 10 vr-dagger-policy-trace ;;
  trace-logs) docker logs -f vr-dagger-policy-trace ;;
  policy-logs) "${compose[@]}" --profile execute logs -f policy_bridge policy_bridge_execute ;;
  policy-stop) "${compose[@]}" --profile execute stop policy_bridge policy_bridge_execute ;;
  check) "${compose[@]}" run --rm --no-deps recorder --check-only ;;
  down) "${compose[@]}" --profile execute --profile dagger down ;;
  *) echo 'Usage: capture.sh {build|cameras|logs|check|record|buttons|button-logs|buttons-stop|policy-bridge|policy-bridge-execute|policy-logs|policy-stop|trace|trace-start|trace-stop|trace-logs|dagger-bridge|dagger-logs|dagger-stop|dagger-record|dagger-buttons|dagger-button-logs|dagger-buttons-stop|down}' ;;
esac
