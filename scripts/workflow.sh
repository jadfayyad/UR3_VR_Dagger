#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
# Literal, whitelisted configuration only; never execute a config file.
if [[ -f config/workflow.env ]]; then
  while IFS='=' read -r key value; do
    case "$key" in
      POLICY_PATH|DIFFUSION_SCHEDULER|DIFFUSION_STEPS|POLICY_GRIPPER_MODE|GRIPPER_OPEN_THRESHOLD|GRIPPER_CLOSE_THRESHOLD)
        if [[ ! -v $key ]]; then export "$key=$value"; fi ;;
    esac
  done < config/workflow.env
fi
backend_root="${TELEOP_ROOT:-$project_root/../ur3-vr-teleoperation}"
action="${1:-help}"
if (($#)); then shift; fi
case "$action" in
  backend) exec bash "$backend_root/scripts/run.sh" "$@" ;;
  cameras|check) exec bash scripts/capture.sh "$action" "$@" ;;
  capture) exec bash scripts/capture.sh "$@" ;;
  vr)
    if (($#)); then echo 'Usage: workflow.sh vr' >&2; exit 2; fi
    exec bash "$backend_root/scripts/run.sh" mode VR ;;
  policy|dagger)
    # Same runner for autonomous testing and interventions; no automatic p/VR selection.
    if [[ " ${*} " == *" --help "* ]]; then exec uv run --frozen python scripts/dagger_rollout.py --help; fi
    : "${POLICY_PATH:?Set POLICY_PATH to a pretrained_model directory}"
    [[ -f "$POLICY_PATH/config.json" ]] || { echo 'Invalid POLICY_PATH: config.json missing' >&2; exit 2; }
    bash scripts/capture.sh dagger-bridge
    options=()
    [[ -z "${GRIPPER_OPEN_THRESHOLD:-}" ]] || options+=("--gripper-open-threshold=$GRIPPER_OPEN_THRESHOLD")
    [[ -z "${GRIPPER_CLOSE_THRESHOLD:-}" ]] || options+=("--gripper-close-threshold=$GRIPPER_CLOSE_THRESHOLD")
    exec bash scripts/dagger_rollout.sh "${options[@]}" "$@" ;;
  record)
    selection="${1:-}"; operation="${2:-start}"
    [[ $# -le 2 ]] || { echo 'Usage: workflow.sh record {demonstration|corrections} [start|stop|logs]' >&2; exit 2; }
    case "$selection:$operation" in
      demonstration:start) command=buttons ;; demonstration:stop) command=buttons-stop ;; demonstration:logs) command=button-logs ;;
      corrections:start) command=dagger-buttons ;; corrections:stop) command=dagger-buttons-stop ;; corrections:logs) command=dagger-button-logs ;;
      *) echo 'Usage: workflow.sh record {demonstration|corrections} [start|stop|logs]' >&2; exit 2 ;;
    esac
    exec bash scripts/capture.sh "$command" ;;
  convert) exec uv run --frozen python scripts/convert_dataset.py "$@" ;;
  merge)
    kind="${1:-}"; if (($#)); then shift; fi
    case "$kind" in
      demonstration) exec uv run --frozen python scripts/merge_gripper_v3.py "$@" ;;
      corrections) exec uv run --frozen python scripts/merge_dagger.py "$@" ;;
      *) echo 'Usage: workflow.sh merge {demonstration|corrections} [arguments]' >&2; exit 2 ;;
    esac ;;
  train)
    : "${ACTUAL_DATASET_ROOT:?Set ACTUAL_DATASET_ROOT explicitly}"
    : "${ACTUAL_TRAIN_OUTPUT:?Set a new ACTUAL_TRAIN_OUTPUT explicitly}"
    exec bash scripts/train_gripper_v3.sh "$@" ;;
  trace) exec bash scripts/capture.sh trace "$@" ;;
  help|-h|--help)
    cat <<'HELP'
Usage: bash scripts/workflow.sh COMMAND [arguments]
  backend build|rtde|mode STOP|logs|ps|shell|topics|down   Backend commands
  cameras | check | capture COMMAND                    Capture services/logs
  vr                                                  Select manual VR (no recording)
  policy|dagger [--execute] [--gripper-mode ...] [...]   Common keyboard runner, p/v/s/q
  record demonstration|corrections [start|stop|logs]     B recorder; separate destinations
  convert inspect|convert|batch PATH --selection auto|demonstration|corrections [...]
  merge demonstration|corrections [...]                Create a new aggregated dataset
  train [...]                                         Explicit dataset/output environment required
  trace [--duration SECONDS]                           Passive diagnostic recording
Config: config/workflow.env; environment overrides config; runner CLI overrides both.
POLICY_PATH is required. Without --execute runner keys never select physical control.
Finish the current bag/runner before changing scenarios. Backend startup remains explicit.
HELP
    ;;
  *) echo "Unknown workflow command: $action" >&2; exit 2 ;;
esac
