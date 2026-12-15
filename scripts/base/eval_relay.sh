#!/usr/bin/env bash
# Common ReLay evaluation pipeline: options, condition queues, logs and final ACC.
set -euo pipefail

# ========== Environment ==========
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAY_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
export RELAY_ROOT
export PYTHONPATH="${RELAY_ROOT}/lmms-eval:${RELAY_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export LMMS_EVAL_PLUGINS="evaluation"
cd "${RELAY_ROOT}"
PYTHON_BIN="${PYTHON:-python}"

usage() {
	cat <<'HELP'
Usage: bash scripts/base/eval_relay.sh --model 7b|30b|9b [options]
    --method relay             Method (also accepts --zip-method relay)
    --config PATH              Model profile YAML; defaults to relay/yaml/config_*.yaml
    --tasks TASK...            avut_human worldsense omnivideobench (space-separated string also accepted)
    --ratios R...              25 15 10 (space- or semicolon-separated string also accepted)
    --gpu ID                   GPU IDs, e.g. 0 or 0,1,2,3 (default: 0)
    --data DIR                 Prepared JSONL directory (default: data)
    --output DIR               Results root (default: outputs)
    --encoder-cache DIR        Existing model-specific encoder cache
    --encoder-cache-mode MODE  readwrite (default), read, or verify
    --model-path DIR           Local model snapshot; otherwise use pinned Hugging Face revision
    --local-files-only         Disable model downloads
    --limit N                  Partial evaluation; not final benchmark accuracy
    --dry-run                  Print JSON plans without creating outputs or loading weights
    -h, --help                 Show this help
Relative paths resolve from the ReLay repository root.
Install dependencies beforehand with: bash scripts/base/setup.sh
HELP
}
fail() {
	printf 'ERROR: %s\n' "$*" >&2
	exit 2
}
need_value() { [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "$1 requires a value"; }

# ========== Parse args ==========
model=""
method="relay"
config_arg=""
gpu="0"
data_dir="${RELAY_ROOT}/data"
output_root=""
encoder_cache=""
encoder_cache_mode="readwrite"
model_path=""
limit=""
local_files_only=false
dry_run=false
tasks_list=(avut_human worldsense omnivideobench)
ratios_list=(25 15 10)

while [[ $# -gt 0 ]]; do
	case "$1" in
	--model)
		need_value "$@"
		model="$2"
		shift 2
		;;
	--method | --zip-method)
		need_value "$@"
		method="$2"
		shift 2
		;;
	--config)
		need_value "$@"
		config_arg="$2"
		shift 2
		;;
	--gpu)
		need_value "$@"
		gpu="$2"
		shift 2
		;;
	--data)
		need_value "$@"
		data_dir="$2"
		shift 2
		;;
	--output)
		need_value "$@"
		output_root="$2"
		shift 2
		;;
	--encoder-cache)
		need_value "$@"
		encoder_cache="$2"
		shift 2
		;;
	--encoder-cache-mode)
		need_value "$@"
		encoder_cache_mode="$2"
		shift 2
		;;
	--model-path)
		need_value "$@"
		model_path="$2"
		shift 2
		;;
	--limit)
		need_value "$@"
		limit="$2"
		shift 2
		;;
	--local-files-only)
		local_files_only=true
		shift
		;;
	--dry-run)
		dry_run=true
		shift
		;;
	--tasks)
		shift
		tasks_list=()
		while [[ $# -gt 0 && "$1" != --* ]]; do
			read -r -a parts <<<"$1"
			tasks_list+=("${parts[@]}")
			shift
		done
		[[ ${#tasks_list[@]} -gt 0 ]] || fail '--tasks requires at least one task'
		;;
	--ratios)
		shift
		ratios_list=()
		while [[ $# -gt 0 && "$1" != --* ]]; do
			read -r -a parts <<<"${1//;/ }"
			ratios_list+=("${parts[@]}")
			shift
		done
		[[ ${#ratios_list[@]} -gt 0 ]] || fail '--ratios requires at least one R profile'
		;;
	-h | --help)
		usage
		exit 0
		;;
	*) fail "Unknown argument: $1 (use --help)" ;;
	esac
done

# ========== Model / profile ==========
[[ "$method" == relay ]] || fail 'This entry point supports --method relay only'
case "$model" in
7b) default_config='relay/yaml/config_qwen25_7b.yaml' ;;
30b) default_config='relay/yaml/config_qwen3_30b.yaml' ;;
9b) default_config='relay/yaml/config_omnivinci_9b.yaml' ;;
*) fail '--model must be 7b, 30b, or 9b' ;;
esac
output_root="${output_root:-${RELAY_ROOT}/outputs/${model}}"
config_path="${config_arg:-$default_config}"
[[ "$config_path" = /* ]] || config_path="${RELAY_ROOT}/${config_path}"
[[ "$data_dir" = /* ]] || data_dir="${RELAY_ROOT}/${data_dir}"
[[ "$output_root" = /* ]] || output_root="${RELAY_ROOT}/${output_root}"
[[ -f "$config_path" ]] || fail "Config not found: ${config_path}"
[[ "$gpu" =~ ^[0-9]+(,[0-9]+)*$ ]] || fail '--gpu requires comma-separated GPU IDs'

IFS=',' read -r -a gpu_ids <<<"$gpu"
declare -A seen_gpus=()
for gpu_id in "${gpu_ids[@]}"; do
	[[ -z "${seen_gpus[$gpu_id]:-}" ]] || fail 'Duplicate GPU ID'
	seen_gpus[$gpu_id]=1
done
num_shards="${#gpu_ids[@]}"
[[ -z "$limit" || "$limit" =~ ^[1-9][0-9]*$ ]] || fail '--limit must be a positive integer'
command -v "$PYTHON_BIN" >/dev/null || fail "Python not found: ${PYTHON_BIN}"
for task in "${tasks_list[@]}"; do
	case "$task" in avut_human | worldsense | omnivideobench) ;; *) fail "Unsupported task: ${task}" ;; esac
done
for ratio in "${ratios_list[@]}"; do
	case "$ratio" in 25 | 15 | 10) ;; *) fail "Unsupported R profile: ${ratio}; use 25, 15, or 10" ;; esac
done

common_args=(--model "$model" --config "$config_path")
limit_args=()
[[ -z "$limit" ]] || limit_args+=(--limit "$limit")
worker_args=("${limit_args[@]}")
[[ -z "$encoder_cache" ]] || worker_args+=(--encoder-cache "$encoder_cache" --encoder-cache-mode "$encoder_cache_mode")
[[ -z "$model_path" ]] || worker_args+=(--model-path "$model_path")
if "$local_files_only"; then worker_args+=(--local-files-only); fi

# Planning stays machine-readable and performs no GPU work.
if "$dry_run"; then
	exec "$PYTHON_BIN" -m evaluation.plan "${common_args[@]}" \
		--tasks "${tasks_list[@]}" --ratios "${ratios_list[@]}" \
		--gpu "$gpu" --num-shards "$num_shards" --data "$data_dir" --output "$output_root" \
		"${worker_args[@]}" --dry-run
fi

run_shard() {
	local rank="$1" device="$2" shard_output="$output_dir"
	local task_dir status=0
	task_dir="$(mktemp -d "${TMPDIR:-/tmp}/relay-task.XXXXXXXX")" || return $?
	local shard_args=()
	if ((num_shards > 1)); then
		shard_output="$output_dir/shards/$rank"
		shard_args=(--num-shards "$num_shards" --shard-index "$rank")
	fi
	mkdir -p "$shard_output"
	export RELAY_LMMS_CONDITION="$task_dir/condition.json"
	"$PYTHON_BIN" -m evaluation.plan "${common_args[@]}" --prepare \
		--tasks "$task" --ratios "$ratio" --data "$data_dir" --output "$output_root" \
		"${worker_args[@]}" "${shard_args[@]}" --task-dir "$task_dir" || {
		status=$?
		rm -rf -- "$task_dir"
		return "$status"
	}
	# More GPUs than documents: do not start a model for an empty partition.
	[[ -s "$task_dir/documents.jsonl" ]] || {
		rm -rf -- "$task_dir"
		return 0
	}
	CUDA_VISIBLE_DEVICES="$device" "$PYTHON_BIN" -u -m accelerate.commands.launch \
		--num_processes 1 --num_machines 1 --mixed_precision no --dynamo_backend no \
		-m lmms_eval --model relay --tasks "relay_${task}" \
		--include_path "$task_dir" --batch_size 1 || status=$?
	rm -rf -- "$task_dir"
	return "$status"
}

run_condition() {
	if ((num_shards == 1)); then
		run_shard 0 "${gpu_ids[0]}"
		return $?
	fi
	local rank pid status=0 merge_status=0
	local -a shard_pids=()
	for ((rank = 0; rank < num_shards; rank++)); do
		run_shard "$rank" "${gpu_ids[$rank]}" &
		shard_pids+=("$!")
	done
	# Wait for every worker, even if one fails; never relaunch an in-flight job.
	for pid in "${shard_pids[@]}"; do
		wait "$pid" || status=$?
	done
	"$PYTHON_BIN" -m evaluation.results merge --output "$output_dir" \
		--documents "$data_dir/$task.jsonl" --task "$task" --num-shards "$num_shards" \
		"${limit_args[@]}" || merge_status=$?
	((status == 0)) || return "$status"
	return "$merge_status"
}

if [[ -n "$encoder_cache" ]]; then
	cache_check="$encoder_cache/objects"
	[[ "$model" != 9b ]] || cache_check="$encoder_cache"
	if [[ "$model" != 7b && "$encoder_cache_mode" != read ]]; then
		fail '30B/9B existing caches require --encoder-cache-mode read'
	fi
	[[ "$encoder_cache_mode" == readwrite || -d "$cache_check" ]] || fail "Encoder cache missing: $cache_check"
fi

# Generate missing inputs before starting GPU workers; preserve existing JSONLs.
for task in "${tasks_list[@]}"; do
	if [[ ! -s "$data_dir/$task.jsonl" ]]; then
		"$PYTHON_BIN" -m evaluation.prepare_data --ensure --task "$task" \
			--output "$data_dir/$task.jsonl" || exit 2
	fi
done

# ========== Main loop ==========
# One condition at a time, with one worker per GPU. A failed task blocks its later R conditions;
# independent tasks continue. Workers preserve failed-document evidence on resume.
queue_internal="$("$PYTHON_BIN" -m evaluation.common "$output_root")"
mkdir -p "$queue_internal"
run_id="$(date -u +%Y%m%dT%H%M%SZ)_$$"
failures_file="$queue_internal/queue_${run_id}.failures.jsonl"
: >"$failures_file"
declare -A blocked_tasks=()
for ratio in "${ratios_list[@]}"; do
	for task in "${tasks_list[@]}"; do
		if [[ -n "${blocked_tasks[$task]:-}" ]]; then
			printf '>>> [relay] SKIP model=%s R=%s task=%s (earlier failure)\n' "$model" "$ratio" "$task"
			continue
		fi
		output_dir="${output_root}/r${ratio}/${task}"
		mkdir -p "$output_dir"
		printf '>>> [relay] model=%s R=%s task=%s GPU=%s\n' "$model" "$ratio" "$task" "$gpu"
		printf '    config=%s\n    output=%s\n' "$config_path" "$output_dir"
		if run_condition; then
			printf '>>> [relay] COMPLETED R=%s task=%s\n' "$ratio" "$task"
		else
			code=$?
			if [[ "$code" == 130 || "$code" == 143 ]]; then exit "$code"; fi
			printf '{"ratio":%s,"task":"%s","returncode":%s}\n' "$ratio" "$task" "$code" >>"$failures_file"
			blocked_tasks[$task]=1
			printf '>>> [relay] FAILED R=%s task=%s exit=%s\n' "$ratio" "$task" "$code" >&2
		fi
	done
done

# ========== Final results ==========
# The shared reporter keeps failed/pending states visible and prints final ACC.
"$PYTHON_BIN" -m evaluation.results report --model "$model" \
	--ratios "${ratios_list[@]}" --output "$output_root" --queue-failures "$failures_file" \
	"${limit_args[@]}"
