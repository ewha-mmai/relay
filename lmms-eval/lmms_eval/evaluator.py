# Evaluation pipeline: model setup, task requests, inference, scoring, and aggregation.
# CLI entry: __main__.py -> simple_evaluate() -> evaluate().

import collections
import itertools
import json
import os
import random
from typing import Callable, List, Optional, Union

import numpy as np
import torch
import torch.distributed as dist
from accelerate import Accelerator
from loguru import logger as eval_logger
from tqdm import tqdm

import lmms_eval.api
import lmms_eval.api.metrics
import lmms_eval.api.registry
from lmms_eval.evaluator_utils import (
    consolidate_group_results,
    consolidate_results,
    get_sample_size,
    get_subtask_list,
    get_task_list,
    prepare_print_tasks,
    print_writeout,
    run_task_tests,
)
from lmms_eval.llm_judge.launcher import get_launcher
from lmms_eval.loggers.evaluation_tracker import EvaluationTracker
import lmms_eval.models
from lmms_eval.tasks import TaskManager, get_task_dict
from lmms_eval.utils import (
    create_iterator,
    get_datetime_str,
    get_git_commit_hash,
    handle_non_serializable,
    hash_string,
    positional_deprecated,
    run_task_tests,
    simple_parse_args_string,
)


@positional_deprecated
def simple_evaluate(
    model,
    model_args: Optional[Union[str, dict]] = None,
    launcher_args: Optional[Union[str, dict]] = None,
    tasks: Optional[List[Union[str, dict, object]]] = None,
    num_fewshot: Optional[int] = None,
    batch_size: Optional[Union[int, str]] = None,
    max_batch_size: Optional[int] = None,
    device: Optional[str] = None,
    use_cache: Optional[str] = None,
    cache_requests: bool = False,
    rewrite_requests_cache: bool = False,
    delete_requests_cache: bool = False,
    limit: Optional[Union[int, float]] = None,
    bootstrap_iters: int = 100000,
    check_integrity: bool = False,
    write_out: bool = False,
    log_samples: bool = True,
    evaluation_tracker: Optional[EvaluationTracker] = None,
    system_instruction: Optional[str] = None,
    apply_chat_template: bool = False,
    fewshot_as_multiturn: bool = False,
    gen_kwargs: Optional[str] = None,
    task_manager: Optional[TaskManager] = None,
    verbosity: str = "INFO",
    predict_only: bool = False,
    random_seed: int = 0,
    numpy_random_seed: int = 1234,
    torch_random_seed: int = 1234,
    fewshot_random_seed: int = 1234,
    datetime_str: str = get_datetime_str(),
    distributed_executor_backend: str = "accelerate",
    cli_args=None,
    force_simple: bool = False,
):
    """Prepare a model and configured tasks, then run the evaluation pipeline.

    Set random seeds, parse runtime options, instantiate or reuse a model wrapper,
    apply task overrides, and delegate request execution and scoring to evaluate().
    Return results with run metadata on global rank zero and None on other ranks.
    """
    # Seed Python, NumPy, and PyTorch independently; None leaves a generator unchanged.
    seed_message = []
    if random_seed is not None:
        # See https://github.com/EleutherAI/lm-evaluation-harness/pull/1412
        seed_message.append(f"Setting random seed to {random_seed}")
        random.seed(random_seed)

    if numpy_random_seed is not None:
        seed_message.append(f"Setting numpy seed to {numpy_random_seed}")
        np.random.seed(numpy_random_seed)

    if torch_random_seed is not None:
        seed_message.append(f"Setting torch manual seed to {torch_random_seed}")
        torch.manual_seed(torch_random_seed)

    if seed_message:
        eval_logger.info(" | ".join(seed_message))

    assert tasks != [], (
        "No tasks specified, or no tasks found. Please verify the task names."
    )

    assert distributed_executor_backend in {"accelerate", "torchrun"}, (
        f"Invalid distributed executor backend: {distributed_executor_backend}. Choose either 'accelerate' or 'torchrun'."
    )

    # Parse CLI generation overrides, which take precedence over task YAML settings.
    if gen_kwargs:
        gen_kwargs = simple_parse_args_string(gen_kwargs)
        eval_logger.warning(
            f"generation_kwargs specified through cli, these settings will be used over set parameters in yaml tasks."
        )
        if gen_kwargs == "":
            gen_kwargs = None

    if model_args is None:
        model_args = ""

    if launcher_args is not None:
        launcher_args = simple_parse_args_string(launcher_args)
        launcher_name = launcher_args.pop("name")
        eval_launcher = get_launcher(launcher_name)(**launcher_args)
    else:
        eval_launcher = None

    if task_manager is None:
        task_manager = TaskManager(verbosity, model_name=model)

    # Resolve a registry name and construct its model wrapper using model arguments
    # and optional batch-size/device overrides. An existing lmms instance is reused.
    if isinstance(model, str):
        if model_args is None:
            model_args = ""
        lm = lmms_eval.models.get_model(model, force_simple).create_from_arg_string(
            model_args,
            {
                "batch_size": batch_size,
                "max_batch_size": max_batch_size,
                "device": device,
            },
        )
    elif isinstance(model, lmms_eval.api.model.lmms):
        lm = model

    # Resolve task definitions using the simple or chat interface exposed by the model.
    task_type = "simple" if lm.is_simple else "chat"
    task_dict = get_task_dict(tasks, task_manager, task_type)

    def _adjust_config(task_dict):
        """Recursively configure task leaves while preserving nested group mappings.

        Register datasets on the model, apply generation/few-shot overrides,
        select bypass metrics for prediction-only runs, and seed example sampling.
        """
        adjusted_task_dict = {}

        # Recurse through nested task groups, retaining their hierarchy in the adjusted mapping.
        for task_name, task_obj in task_dict.items():
            if isinstance(task_obj, dict):
                adjusted_task_dict = {
                    **adjusted_task_dict,
                    **{task_name: _adjust_config(task_obj)},
                }

            else:
                # Handle a normal task or a grouped leaf represented as a (group, task) tuple.
                task_obj = task_dict[task_name]

                # Unpack grouped leaves to obtain the underlying task object.
                if type(task_obj) == tuple:
                    group, task_obj = task_obj

                    # Skip empty leaves within a task group.
                    if task_obj is None:
                        continue

                # Expose datasets through the model wrapper for implementations that look up
                # original documents while generating responses.
                lm.task_dict[task_name] = task_obj.dataset

                # Merge CLI generation options into generation tasks, overriding matching YAML keys.
                if "generate_until" in task_obj.get_config("output_type"):
                    if gen_kwargs is not None:
                        task_obj.set_config(
                            key="generation_kwargs", value=gen_kwargs, update=True
                        )

                # Replace metrics with bypass in prediction-only mode so outputs can be collected
                # without computing the usual task scores.
                if predict_only:
                    eval_logger.info(
                        f"Processing {task_name} in output-only mode. Metrics will not be calculated!"
                    )
                    # Override metric properties on the configured task instance.
                    task_obj.override_metric(metric_name="bypass")

                # Apply the requested few-shot count unless the task explicitly fixes it at zero.
                if num_fewshot is not None:
                    if (default_num_fewshot := task_obj.get_config("num_fewshot")) == 0:
                        eval_logger.info(
                            f"num_fewshot has been set to 0 for {task_name} in its config. Manual configuration will be ignored."
                        )
                    else:
                        eval_logger.warning(
                            f"Overwriting default num_fewshot of {task_name} from {default_num_fewshot} to {num_fewshot}"
                        )
                        task_obj.set_config(key="num_fewshot", value=num_fewshot)
                else:
                    # Default to zero shots only when neither the caller nor the task specifies a count.
                    if (
                        default_num_fewshot := task_obj.get_config("num_fewshot")
                    ) is None:
                        task_obj.set_config(key="num_fewshot", value=0)

                # Seed few-shot sampling even when the shot count comes from task YAML.
                task_obj.set_fewshot_seed(seed=fewshot_random_seed)

                # Retain the configured task in the adjusted mapping.
                adjusted_task_dict[task_name] = task_obj

        return adjusted_task_dict

    # Apply all task overrides before integrity checks and request construction.
    task_dict = _adjust_config(task_dict)

    # Run optional task-definition tests before model inference.
    if check_integrity:
        run_task_tests(task_list=tasks)

    # Record experiment settings in the optional evaluation tracker for later inspection.
    if evaluation_tracker is not None:
        evaluation_tracker.general_config_tracker.log_experiment_args(
            model_source=model,
            model_args=model_args,
            system_instruction=system_instruction,
            chat_template=lm.chat_template if apply_chat_template else None,
            fewshot_as_multiturn=fewshot_as_multiturn,
        )

    # Read process topology from the launcher environment; defaults describe one process.
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    # Build requests, invoke model methods, process responses, and aggregate metrics.
    results = evaluate(
        lm=lm,
        task_dict=task_dict,
        limit=limit,
        cache_requests=cache_requests,
        rewrite_requests_cache=rewrite_requests_cache,
        bootstrap_iters=bootstrap_iters,
        write_out=write_out,
        log_samples=True if predict_only else log_samples,
        system_instruction=system_instruction,
        apply_chat_template=apply_chat_template,
        fewshot_as_multiturn=fewshot_as_multiturn,
        verbosity=verbosity,
        distributed_executor_backend=distributed_executor_backend,
        cli_args=cli_args,
        eval_server_launcher=eval_launcher,
    )

    # Attach run metadata only on global rank zero. Other processes participate in
    # evaluation and synchronization without returning a final report.
    if global_rank == 0:
        # Choose a stable model identifier for the result configuration.
        if isinstance(model, str):
            model_name = model
        elif hasattr(model, "config") and hasattr(model.config, "_name_or_path"):
            model_name = model.config._name_or_path
        else:
            model_name = type(model).__name__

        # Record model identity and constructor options.
        results["config"] = {
            "model": model_name,
            "model_args": model_args,
        }

        # Record evaluation controls and seeds needed to interpret or reproduce the run.
        results["config"].update(
            {
                "batch_size": batch_size,
                "batch_sizes": (
                    list(lm.batch_sizes.values()) if hasattr(lm, "batch_sizes") else []
                ),
                "device": device,
                "use_cache": use_cache,
                "limit": limit,
                "bootstrap_iters": bootstrap_iters,
                "gen_kwargs": gen_kwargs,
                "random_seed": random_seed,
                "numpy_seed": numpy_random_seed,
                "torch_seed": torch_random_seed,
                "fewshot_seed": fewshot_random_seed,
            }
        )

        # Record the source revision and evaluation timestamp.
        results["git_hash"] = get_git_commit_hash()
        results["date"] = datetime_str

        return results

    else:
        # Non-reporting ranks do not return a result dictionary.
        return None


decontaminate_suffix = "_decontaminate"


@positional_deprecated
def evaluate(
    lm: "LM",
    task_dict,
    limit: Optional[int] = None,
    cache_requests: bool = False,
    rewrite_requests_cache: bool = False,
    bootstrap_iters: Optional[int] = 100000,
    write_out: bool = False,
    log_samples: bool = True,
    system_instruction: Optional[str] = None,
    apply_chat_template: bool = False,
    fewshot_as_multiturn: bool = False,
    verbosity: str = "INFO",
    distributed_executor_backend: str = "accelerate",
    eval_server_launcher: Optional[Union[str, Callable]] = None,
    cli_args=None,
):
    """Execute task requests and aggregate model responses into evaluation results.

    Build rank-partitioned requests, dispatch them to model methods, apply response
    filters, and score documents. Gather distributed samples and metric values
    before computing task/group aggregates on the reporting rank. Other ranks
    return None after synchronization.
    """
    # Allocate containers for task results, configurations, samples, and model requests.
    results = collections.defaultdict(dict)
    versions = collections.defaultdict(dict)
    configs = collections.defaultdict(dict)
    samples = collections.defaultdict(list)
    requests = collections.defaultdict(list)

    # Track grouped output, padding counts, aliases, and few-shot metadata.
    results_agg = collections.defaultdict(dict)
    groups_agg = collections.defaultdict(dict)
    padding_requests = collections.defaultdict(int)
    task_hierarchy = collections.defaultdict(list)
    task_order = collections.defaultdict(int)
    task_group_alias = collections.defaultdict(dict)
    num_fewshot = collections.defaultdict(int)

    # Read this launch group's local/global rank and process count.
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    # Read optional job-group coordinates used to partition documents across launches.
    shard_group_index = int(os.environ.get("LMMS_EVAL_JOB_GROUP_INDEX", 0))
    shard_group_count = int(os.environ.get("LMMS_EVAL_JOB_GROUPS", 1))

    # Reject invalid job-group coordinates before computing document partitions.
    if shard_group_count < 1:
        raise ValueError(f"LMMS_EVAL_JOB_GROUPS must be >= 1, got {shard_group_count}")
    if shard_group_index < 0 or shard_group_index >= shard_group_count:
        raise ValueError(
            f"LMMS_EVAL_JOB_GROUP_INDEX must be in [0, {shard_group_count - 1}], got {shard_group_index}"
        )

    # Convert this launch group's rank to a rank across all evaluation groups.
    # Example: group index 1, world size 4, rank 2 gives evaluation rank 6.
    eval_rank = global_rank + shard_group_index * world_size

    # Compute the total number of document partitions across all job groups.
    # Example: two groups of four processes produce eight partitions.
    eval_world_size = world_size * shard_group_count

    eval_logger.info(
        f"Running on rank {global_rank} (local rank {local_rank}), "
        f"eval shard rank {eval_rank}/{eval_world_size} "
        f"(group {shard_group_index + 1}/{shard_group_count})"
    )

    # Flatten the task hierarchy into task-output objects used by the evaluation loop.
    eval_tasks = get_task_list(task_dict)

    # Build a task-name lookup while preparing each task below.
    name_to_task = {}

    # Bypass-only metrics require sample logging to preserve the generated outputs.
    if not log_samples:
        if not all(
            "bypass" not in getattr(task_output.task, "_metric_fn_list", {}).keys()
            for task_output in eval_tasks
        ):
            raise ValueError("log_samples must be True for 'bypass' metric-only tasks")

    # Create an Accelerator if the model does not already provide one; it is used
    # for rank synchronization and gathering under the Accelerate backend.
    if distributed_executor_backend == "accelerate" and not hasattr(lm, "accelerator"):
        lm.accelerator = Accelerator()

    # Build requests from dataset documents and collect them by model method.
    # Inference starts only after all tasks have been prepared.
    for task_output in eval_tasks:
        task: Task = task_output.task
        task_name = task_output.task_name

        # Make the CLI namespace available to task-specific code.
        task.args = cli_args

        # Register this task in the name lookup.
        name_to_task[task_name] = task

        # Record group membership, or register a standalone task as its own root.
        if type(task) == tuple:
            group_name, task = task
            task_hierarchy[group_name].append(task_name)
            versions[group_name] = "N/A"
        else:
            group_name = None
            task_hierarchy[task_name] = []

        # Ignore empty task entries.
        if task is None:
            continue

        # Snapshot version and configuration metadata for the final report.
        versions[task_name] = task.VERSION
        configs[task_name] = dict(task.dump_config())

        if "num_fewshot" in configs[task_name]:
            n_shot = configs[task_name]["num_fewshot"]
        else:
            n_shot = 0
        num_fewshot[task_name] = n_shot

        # Collect task/group display aliases for printed tables.
        if "task_alias" in configs[task_name]:
            task_group_alias[task_name] = configs[task_name]["task_alias"]

        if (
            ("group_alias" in configs[task_name])
            and (group_name not in task_group_alias)
            and (group_name is not None)
        ):
            task_group_alias[group_name] = configs[task_name]["group_alias"]

        # Resolve the effective document count, applying an optional absolute/fractional limit.
        limit = get_sample_size(task, limit)

        # Build model requests for this evaluation rank's document partition.
        # Forward request-cache and prompt-formatting options to the task.
        task.build_all_requests(
            limit=limit,
            rank=eval_rank,
            world_size=eval_world_size,
            cache_requests=cache_requests,
            rewrite_requests_cache=rewrite_requests_cache,
            system_instruction=system_instruction,
            apply_chat_template=apply_chat_template,
            fewshot_as_multiturn=fewshot_as_multiturn,
            chat_template=getattr(lm, "apply_chat_template")
            if apply_chat_template
            else None,
            tokenizer_name=getattr(lm, "tokenizer_name", "")
            if apply_chat_template
            else "",
        )

        eval_logger.debug(
            f"Task: {task_output.task_name}; number of requests on this rank: {len(task._instances)}"
        )
        if write_out:
            eval_logger.warning(
                "DEPRECATION WARNING: --write_out is deprecated and will be removed in v0.5.0. "
                "Use --log_samples instead for saving model outputs and debugging. "
                "The write_out flag only prints the first few documents and impacts performance."
            )
            print_writeout(task)

        # Group instances by the model method they require, such as generate_until
        # or loglikelihood. Multiple-choice tasks may emit several scoring requests.
        for instance in task.instances:
            reqtype = instance.request_type
            requests[reqtype].append(instance)

        # Gather per-rank request counts within this launch group. Padding equalizes
        # forward-call counts for backends that require ranks to advance together.
        if world_size > 1:
            if distributed_executor_backend == "accelerate":
                instances_rnk = torch.tensor(len(task._instances), device=lm.device)
                gathered_item = (
                    lm.accelerator.gather(instances_rnk).cpu().detach().numpy().tolist()
                )
            elif distributed_executor_backend == "torchrun":
                instances_rnk = torch.tensor(len(task._instances), device=lm.device)
                gathered_item = torch.zeros(
                    world_size * 1, dtype=instances_rnk.dtype, device=lm.device
                )
                dist.all_gather_into_tensor(gathered_item, instances_rnk)
                gathered_item = gathered_item.cpu().detach().numpy().tolist()
            else:
                raise ValueError(
                    f"Invalid distributed_executor_backend: {distributed_executor_backend}. Choose either 'accelerate' or 'torchrun'."
                )

            # "multiple_choice" task types dispatch (several) "loglikelihood" request types
            reqtype = (
                "loglikelihood"
                if task.OUTPUT_TYPE == "multiple_choice"
                else task.OUTPUT_TYPE
            )
            # compute number of pseudo-batches to pad with (FSDP/DDP require even batches among ranks)
            numpad = max(gathered_item) - gathered_item[lm.rank]
            # todo: may not account for padding in cases like SquadV2 which has multiple req types
            padding_requests[reqtype] += numpad

    # Run inference once per request type, using the corresponding model method.
    for reqtype, reqs in requests.items():
        eval_logger.info("Running {} requests".format(reqtype))

        # Repeat request references according to each instance's configured repeat count.
        cloned_reqs = []
        for req in reqs:
            cloned_reqs.extend([req] * req.repeats)

        # Pad shorter ranks by repeating the last request so forward counts match.
        if (world_size > 1) and (padding_requests[reqtype] > 0):
            for _ in range(padding_requests[reqtype]):
                cloned_reqs.extend([req] * req.repeats)

        # Dispatch dynamically: generate_until calls lm.generate_until(cloned_reqs),
        # while loglikelihood calls the corresponding scoring method.
        resps = getattr(lm, reqtype)(cloned_reqs)

        # Append responses to their originating instances for filtering and scoring.
        for x, req in zip(resps, cloned_reqs):
            req.resps.append(x)

        if world_size > 1:
            if distributed_executor_backend == "accelerate":
                lm.accelerator.wait_for_everyone()
            elif distributed_executor_backend == "torchrun":
                dist.barrier()
            else:
                raise ValueError(
                    f"Invalid distributed_executor_backend: {distributed_executor_backend}. Choose either 'accelerate' or 'torchrun'."
                )

    # Call the model-specific cleanup hook after inference and before postprocessing.
    lm.clean()

    # Use the combined job-group coordinates for document postprocessing.
    RANK = eval_rank
    WORLD_SIZE = eval_world_size
    if eval_server_launcher is not None and RANK == 0:
        eval_server_launcher.launch()

    if world_size > 1:
        if distributed_executor_backend == "accelerate":
            lm.accelerator.wait_for_everyone()
        elif distributed_executor_backend == "torchrun":
            dist.barrier()

    # Apply task response filters, then compute document-level metrics.
    for task_output in eval_tasks:
        task = task_output.task
        task.apply_filters()

        # Regroup instances by document because one document can produce multiple requests.
        instances_by_doc_id = collections.defaultdict(list)
        for instance in task.instances:
            instances_by_doc_id[instance.doc_id].append(instance)

        # Restore request order within each document using its instance index.
        for instances in instances_by_doc_id.values():
            instances.sort(key=lambda x: x.idx)

        # Score each filter pipeline separately; raw and filtered responses may yield
        # different values for the same metric.
        for filter_key in task.instances[0].filtered_resps.keys():
            if cli_args is not None and not cli_args.process_with_media:
                doc_iterator = create_iterator(
                    enumerate(task.eval_docs_no_media),
                    rank=RANK,
                    limit=int(limit) if limit else None,
                    world_size=WORLD_SIZE,
                )
            else:
                doc_iterator = task.doc_iterator(
                    rank=RANK, limit=limit, world_size=WORLD_SIZE
                )
            doc_iterator_for_counting = (
                itertools.islice(range(len(task.test_docs())), RANK, limit, WORLD_SIZE)
                if task.has_test_docs()
                else itertools.islice(
                    range(len(task.validation_docs())), RANK, limit, WORLD_SIZE
                )
            )
            total_docs = sum(1 for _ in doc_iterator_for_counting)
            pbar = tqdm(total=total_docs, desc=f"Postprocessing", disable=(RANK != 0))
            for doc_id, doc in doc_iterator:
                requests = instances_by_doc_id[doc_id]

                # Convert filtered model responses into metrics through the task's scoring function.
                metrics = task.process_results(
                    doc,
                    [req.filtered_resps[filter_key] for req in requests],
                )

                # Optionally retain document metadata, targets, responses, and scores per sample.
                if log_samples:
                    target = task.doc_to_target(doc)
                    saved_doc = {}
                    for key, value in doc.items():
                        # Exclude image fields and decoded audio arrays from sample artifacts.
                        if "image" not in key:
                            if isinstance(value, dict) and "array" in value:
                                continue
                            else:
                                saved_doc[key] = value
                    filtered_arguments = []
                    for req in requests:
                        # Retain arguments with supported top-level types; omit callables.
                        # Nested list/dict values are retained without recursive validation.
                        for value in req.args:
                            if isinstance(
                                value, (str, int, float, bool, list, dict, type(None))
                            ):
                                filtered_arguments.append(value)

                    example = {
                        "doc_id": doc_id,
                        "doc": saved_doc,
                        "target": target,
                        "arguments": filtered_arguments,
                        "resps": [req.resps for req in requests],
                        "filtered_resps": [
                            req.filtered_resps[filter_key] for req in requests
                        ],
                        "doc_hash": hash_string(
                            json.dumps(
                                requests[0].doc,
                                indent=2,
                                default=handle_non_serializable,
                                ensure_ascii=False,
                            )
                        ),
                    }
                    example.update(metrics)
                    task_output.logged_samples.append(example)
                for metric, value in metrics.items():
                    task_output.sample_metrics[(metric, filter_key)].append(value)
                pbar.update(1)

            pbar.close()

    # Gather logged samples and metric values on rank zero before aggregation.
    # These collectives require a compatible initialized distributed process group.
    if WORLD_SIZE > 1:
        # first gather logged samples across all ranks
        for task_output in eval_tasks:
            if log_samples:
                full_samples = [None] * WORLD_SIZE if RANK == 0 else None
                per_rank_samples = []
                for sample in task_output.logged_samples:
                    per_rank_samples.append(sample)

                torch.distributed.gather_object(
                    obj=per_rank_samples,
                    object_gather_list=full_samples,
                    dst=0,
                )

                if RANK == 0:
                    task_output.logged_samples = list(
                        itertools.chain.from_iterable(full_samples)
                    )

            # then collect metrics across all ranks
            for metrics in task_output.sample_metrics:
                metric_list = [None] * WORLD_SIZE if RANK == 0 else None
                torch.distributed.gather_object(
                    obj=task_output.sample_metrics[metrics],
                    object_gather_list=metric_list,
                    dst=0,
                )
                if RANK == 0:
                    task_output.sample_metrics[metrics] = list(
                        itertools.chain.from_iterable(metric_list)
                    )

        dist.barrier()  # Ensure all processes are synced before proceeding

    # Aggregate metrics and construct the report only on the reporting rank.
    if RANK == 0:
        if eval_server_launcher is not None:
            eval_server_launcher.clean()

        # Aggregate per-document values into task metrics and optional bootstrap errors.
        for task_output in eval_tasks:
            task_output.calculate_aggregate_metric(bootstrap_iters=bootstrap_iters)

        # Consolidate task metrics, samples, configurations, and reporting metadata.
        (
            results,
            samples,
            configs,
            versions,
            num_fewshot,
            higher_is_better,
        ) = consolidate_results(eval_tasks)

        # Compute group metrics when task results are available.
        if bool(results):
            results, versions, show_group_table, *_ = consolidate_group_results(
                results, versions, task_dict
            )

        results_agg, group_agg = prepare_print_tasks(task_dict, results)
        subtask_list = get_subtask_list(task_dict)

        _higher_is_better = {}
        for group, task_list in subtask_list.items():
            if (
                len(task_list) != 0
            ):  # subtask list will list "task_name": [] for solo tasks
                for task in task_list:
                    for m, h in higher_is_better[task].items():
                        if m not in _higher_is_better.keys():
                            _higher_is_better[m] = h

                        if (
                            m in _higher_is_better
                            and _higher_is_better[m] is not None
                            and _higher_is_better[m] != h
                        ):
                            eval_logger.warning(
                                f"Higher_is_better values for metric {m} in group {group} are not consistent. Defaulting to None."
                            )
                            _higher_is_better[m] = None
                higher_is_better[group] = _higher_is_better

        # Build the final report with task/group scores, configurations, and sample counts.
        results_dict = {
            "results": dict(results_agg.items()),
            **(
                {"groups": dict(group_agg.items())}
                if (bool(group_agg) & show_group_table)
                else {}
            ),
            "group_subtasks": dict(reversed(subtask_list.items())),
            "configs": dict(sorted(configs.items())),
            "versions": dict(sorted(versions.items())),
            "n-shot": dict(sorted(num_fewshot.items())),
            "higher_is_better": dict(sorted(higher_is_better.items())),
            "n-samples": {
                task_output.task_name: {
                    "original": len(task_output.task.eval_docs),
                    "effective": min(
                        limit if limit else len(task_output.task.eval_docs),
                        len(task_output.task.eval_docs),
                    ),
                }
                for task_output in eval_tasks
            },
        }

        # Include individual sample records only when sample logging is enabled.
        if log_samples:
            results_dict["samples"] = dict(samples)
    else:
        # Non-reporting ranks return no final report.
        results_dict = None

    # Synchronize all participating ranks before returning from distributed evaluation.
    if WORLD_SIZE > 1:
        if distributed_executor_backend == "accelerate":
            # this should work for torchrun as well since it internally calls torch.distributed.barrier()
            Accelerator().wait_for_everyone()
        elif distributed_executor_backend == "torchrun":
            dist.barrier()
        else:
            raise ValueError(
                f"Invalid distributed_executor_backend: {distributed_executor_backend}. Choose either 'accelerate' or 'torchrun'."
            )

    # Return the report on the reporting rank and None on other ranks.
    return results_dict


def request_caching_arg_to_dict(cache_requests: str) -> dict:
    """Translate the CLI cache policy into evaluator request-cache flags.

    true reuses cached requests; refresh rebuilds them; delete requests removal.
    None or an unrecognized value leaves all flags disabled.
    """
    request_caching_args = {
        "cache_requests": cache_requests in {"true", "refresh"},
        "rewrite_requests_cache": cache_requests == "refresh",
        "delete_requests_cache": cache_requests == "delete",
    }

    return request_caching_args
