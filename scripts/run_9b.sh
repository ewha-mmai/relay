#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# ========== Task list ==========
# Supported tasks: avut_human, worldsense, omnivideobench
# Tasks run in the order listed below for each R.
tasks_list=(
	"avut_human"
	"worldsense"
	"omnivideobench"
)

# ========== Overall retention profiles ==========
ratios_list=(
	"25" # R25
	"15" # R15
	"10" # R10
)

bash "${SCRIPT_DIR}/base/eval_relay.sh" \
	--model "9b" \
	--method "relay" \
	--config "relay/yaml/config_omnivinci_9b.yaml" \
	--tasks "${tasks_list[@]}" \
	--ratios "${ratios_list[@]}" \
	"$@"
