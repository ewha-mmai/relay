# CLI entry point for `python -m lmms_eval` and the installed `lmms-eval` command.
# Execution flow: parse arguments -> expand configurations -> prepare tasks -> evaluate -> save results.

import argparse
import datetime
import importlib
import json
import os
import sys
import traceback
import warnings
from functools import partial

import numpy as np
import torch
import yaml

warnings.simplefilter("ignore", category=DeprecationWarning)

import hashlib
from pathlib import Path
from typing import Union

from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs
from loguru import logger as eval_logger

from lmms_eval import evaluator, utils
from lmms_eval.api.registry import ALL_TASKS
from lmms_eval.evaluator import request_caching_arg_to_dict
from lmms_eval.loggers import EvaluationTracker, WandbLogger
from lmms_eval.tasks import TaskManager
from lmms_eval.utils import (
    handle_non_serializable,
    make_table,
    simple_parse_args_string,
)


def _int_or_none_list_arg_type(
    min_len: int, max_len: int, defaults: str, value: str, split_char: str = ","
):
    """Parse comma-separated integer/None seeds into a fixed-length list.

    A single value is repeated for every seed slot. Short accepted lists are
    padded from defaults; values outside the permitted length raise a CLI error."""

    def parse_value(item):
        item = item.strip().lower()
        if item == "none":
            return None
        try:
            return int(item)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{item} is not an integer or None")

    items = [parse_value(v) for v in value.split(split_char)]
    num_items = len(items)

    if num_items == 1:
        # Makes downstream handling the same for single and multiple values
        items = items * max_len
    elif num_items < min_len or num_items > max_len:
        raise argparse.ArgumentTypeError(
            f"Argument requires {max_len} integers or None, separated by '{split_char}'"
        )
    elif num_items != max_len:
        logging.warning(
            f"Argument requires {max_len} integers or None, separated by '{split_char}'. "
            "Missing values will be filled with defaults."
        )
        default_items = [parse_value(v) for v in defaults.split(split_char)]
        items.extend(
            default_items[num_items:]
        )  # extend items list with missing defaults

    return items


def check_argument_types(parser: argparse.ArgumentParser):
    """Check that non-flag parser actions declare an explicit conversion type.

    This development helper is not called by the normal CLI execution path."""
    for action in parser._actions:
        if action.dest != "help" and not action.const:
            if action.type is None:
                raise ValueError(
                    f"Argument '{action.dest}' doesn't have a type specified."
                )
            else:
                continue


def _handle_non_serializable(o):
    """Convert NumPy integers, sets, and other objects into JSON-compatible values."""
    if isinstance(o, np.int64) or isinstance(o, np.int32):
        return int(o)
    elif isinstance(o, set):
        return list(o)
    else:
        return str(o)


def parse_eval_args() -> argparse.Namespace:
    """Define and parse the lmms-eval command-line interface.

    Accelerate forwards the arguments after ``-m lmms_eval`` to this parser.
    The resulting Namespace is consumed by the evaluation orchestrators below."""
    parser = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)

    # Optional YAML overrides. Each mapping overrides the parsed CLI namespace;
    # a YAML list requests multiple evaluations in this process.
    parser.add_argument(
        "--config",
        default="",
        help="Path to a yaml file specifying all eval arguments, will ignore cli arguments if specified",
    )

    # Model registry key, such as relay or qwen2_5_omni.
    # The evaluator resolves this name to a registered model wrapper.
    parser.add_argument(
        "--model",
        default="hf",
        help="Name of model e.g. `hf`",
    )

    # Comma-separated task names, patterns, a task directory, or a listing command.
    parser.add_argument(
        "--tasks",
        default=None,
        help="To get full list of tasks, use the command lmms-eval --tasks list",
    )

    # Comma-separated constructor options, parsed into keyword arguments by the evaluator.
    # Example: pretrained=/path/to/model,method=baseline,max_num_frames=768.
    parser.add_argument(
        "--model_args",
        default="",
        help="String arguments for model, e.g. `pretrained=EleutherAI/pythia-160m,dtype=float32`",
    )

    # Optional launcher configuration for a local language-model judge.
    parser.add_argument(
        "--launcher_args",
        default=None,
        help="String arguments for launcher for local llm as judge, e.g. `tp=8`, if None then no launcher will be used.",
    )

    # Number of examples to include in few-shot context; zero requests zero-shot evaluation.
    parser.add_argument(
        "--num_fewshot",
        type=int,
        default=None,
        help="Number of examples in few-shot context",
    )

    # batch size.
    # Batch size passed to model construction. Accept a numeric string, auto, or auto:N;
    # the selected model wrapper determines which modes it supports.
    parser.add_argument(
        "--batch_size",
        "-b",
        type=str,
        default=1,
        metavar="auto|auto:N|N",
        help="Acceptable values are 'auto', 'auto:N' or N, where N is an integer. Default 1.",
    )

    # Upper bound for automatic batch-size discovery, when supported by the model.
    parser.add_argument(
        "--max_batch_size",
        type=int,
        default=None,
        metavar="N",
        help="Maximal batch size to try with --batch_size auto.",
    )

    # Optional model device override, for example cuda:0 or cpu.
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (e.g. cuda, cuda:0, cpu)",
    )

    # Output location used by the evaluation tracker for metrics and sample artifacts.
    parser.add_argument(
        "--output_path",
        default=None,
        type=str,
        metavar="= [dir/file.jsonl] [DIR]",
        help="The path to the output file where the result metrics will be saved. If the path is a directory and log_samples is true, the results will be saved in the directory. Else the parent directory will be used.",
    )

    # Per-task document limit. Values below one represent a fraction of the dataset;
    # limited runs are intended for testing rather than final benchmark reporting.
    parser.add_argument(
        "--limit",
        type=float,
        default=None,
        help="Limit the number of examples per task. If <1, limit is a percentage of the total number of examples.",
    )

    # SQLite response-cache path for reusing model outputs across identical requests.
    parser.add_argument(
        "--use_cache",
        "-c",
        type=str,
        default=None,
        metavar="DIR",
        help="A path to a sqlite db file for caching model responses. `None` if not caching.",
    )

    # Request-building cache policy: reuse, rebuild, or delete cached dataset requests.
    parser.add_argument(
        "--cache_requests",
        type=str,
        default=None,
        choices=["true", "refresh", "delete"],
        help="Speed up evaluation by caching the building of dataset requests. `None` if not caching.",
    )

    # Run the task integrity checks before evaluation.
    parser.add_argument(
        "--check_integrity",
        action="store_true",
        help="Whether to run the relevant part of the test suite for the tasks",
    )

    # Legacy prompt-printing flag. Prefer --log_samples for inspection and debugging.
    parser.add_argument(
        "--write_out",
        "-w",
        action="store_true",
        default=False,
        help="DEPRECATED: This flag is deprecated and will be removed in a future version. "
        "For debugging, use --log_samples to save all outputs to files. "
        "This flag prints prompts for the first few documents to console, impacting performance.",
    )

    # Save individual documents and model responses for later analysis.
    parser.add_argument(
        "--log_samples",
        action="store_true",
        default=False,
        help="If True, write out all model outputs and documents for per-sample measurement and post-hoc analysis",
    )

    # Also send saved sample outputs to Weights & Biases when W&B logging is enabled.
    parser.add_argument(
        "--wandb_log_samples",
        action="store_true",
        default=False,
        help="If True, write out all model outputs and documents for per-sample measurement and post-hoc analysis to Weights and Biases",
    )

    # Suffix used when naming sample-output artifacts.
    parser.add_argument(
        "--log_samples_suffix",
        type=str,
        default="model_outputs",
        help="Specify a suffix for the log_samples file name.",
    )

    # Optional system instruction inserted into model prompts.
    parser.add_argument(
        "--system_instruction",
        type=str,
        default=None,
        help="System instruction to be used in the prompt",
    )

    # Apply the model chat template to format role/content messages.
    parser.add_argument(
        "--apply_chat_template",
        action="store_true",
        default=False,
        help="If True, applies the chat template to the prompt",
    )

    # Represent few-shot examples as conversation turns; requires a chat template.
    parser.add_argument(
        "--fewshot_as_multiturn",
        action="store_true",
        default=False,
        help="If True, uses the fewshot as a multi-turn conversation",
    )

    # Print the complete result/configuration JSON after evaluation.
    parser.add_argument(
        "--show_config",
        action="store_true",
        default=False,
        help="If True, shows the the full config of all tasks at the end of the evaluation.",
    )

    # Additional task-definition directory, such as the temporary task prepared by ReLay.
    parser.add_argument(
        "--include_path",
        type=str,
        default=None,
        help="Additional path to include if there are external tasks to include.",
    )

    # Generation keyword overrides passed to the evaluator.
    # Example: temperature=0,top_p=0,max_new_tokens=32.
    parser.add_argument(
        "--gen_kwargs",
        default="",
        help="String arguments for model generation on greedy_until tasks, e.g. `temperature=0,top_k=0,top_p=0`",
    )

    # Console logging threshold, for example INFO, DEBUG, or WARNING.
    parser.add_argument(
        "--verbosity",
        type=str,
        default="INFO",
        help="Log error when tasks are not registered.",
    )

    # Comma-separated options for wandb.init(), such as project=lmms-eval,job_type=eval.
    parser.add_argument(
        "--wandb_args",
        default="",
        help="Comma separated string arguments passed to wandb.init, e.g. `project=lmms-eval,job_type=eval",
    )

    # Timezone used when constructing result timestamps and artifact names.
    parser.add_argument(
        "--timezone",
        default="Asia/Singapore",
        help="Timezone for datetime string, e.g. Asia/Singapore, America/New_York, America/Los_Angeles.",
    )

    # Options for the Hugging Face Hub evaluation tracker.
    parser.add_argument(
        "--hf_hub_log_args",
        type=str,
        default="",
        help="Comma separated string arguments passed to Hugging Face Hub's log function.",
    )

    # Save predictions without computing metrics; this also enables sample logging.
    parser.add_argument(
        "--predict_only",
        "-x",
        action="store_true",
        default=False,
        help="Use with --log_samples. Only model outputs will be saved and metrics will not be evaluated.",
    )

    # Default seed order: Python random, NumPy, PyTorch, and few-shot sampling.
    default_seed_string = "0,1234,1234,1234"

    # Accept one seed for all four generators or separate comma-separated values.
    # Example: 0,None,8,52 leaves the NumPy seed unchanged.
    parser.add_argument(
        "--seed",
        type=partial(_int_or_none_list_arg_type, 3, 4, default_seed_string),
        default=default_seed_string,
        help=(
            "Set seed for python's random, numpy, torch, and fewshot sampling.\n"
            "Accepts a comma-separated list of 4 values for python's random, numpy, torch, and fewshot sampling seeds, "
            "respectively, or a single integer to set the same seed for all four.\n"
            f"The values are either an integer or 'None' to not set the seed. Default is `{default_seed_string}` "
            "(for backward compatibility).\n"
            "E.g. `--seed 0,None,8,52` sets `random.seed(0)`, `torch.manual_seed(8)`, and fewshot sampling seed to 52. "
            "Here numpy's seed is not set since the second value is `None`.\n"
            "E.g, `--seed 42` sets all four seeds to 42."
        ),
    )

    # Allow dataset loading to execute repository-provided code when requested.
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Sets trust_remote_code to True to execute code to create HF Datasets from the Hub",
    )

    # Enable media processing for tasks that require audio/image handling.
    parser.add_argument(
        "--process_with_media",
        action="store_true",
        help="Whether you will process you dataset with audio, image. By default set to False. "
        "In case some benchmarks need to be processed with media, set this flag to True.",
    )

    # Force the simple model interface instead of selecting a chat implementation.
    parser.add_argument(
        "--force_simple",
        action="store_true",
        help="Force the evaluation to use the simple mode of the models",
    )

    # Return parsed options as a Namespace, accessed as args.model, args.tasks, etc.
    args = parser.parse_args()
    return args


def cli_evaluate(args: Union[argparse.Namespace, None] = None) -> None:
    """Orchestrate one or more evaluations from CLI/YAML configuration.

    Configure logging, expand YAML overrides, establish process synchronization,
    evaluate each configuration, and print metrics on processes returning results."""
    # Always parse the process command line first, even when a Namespace is supplied.
    default_args = parse_eval_args()

    # Without command-line arguments or a supplied Namespace, print guidance and exit.
    if args is None and len(sys.argv) == 1:
        print(
            "┌───────────────────────────────────────────────────────────────────────────────┐"
        )
        print(
            "│ Please provide arguments to evaluate the model. e.g.                          │"
        )
        print(
            "│ `lmms-eval --model llava --model_path liuhaotian/llava-v1.6-7b --tasks okvqa` │"
        )
        print(
            "│ Use `lmms-eval --help` for more information.                                  │"
        )
        print(
            "└───────────────────────────────────────────────────────────────────────────────┘"
        )
        sys.exit(1)

    # Overlay explicitly supplied Namespace attributes on the parsed CLI defaults.
    if args:
        for key, value in vars(args).items():
            setattr(default_args, key, value)

    args = default_args

    # Create the optional W&B logger; generate a timestamped name if none is provided.
    if args.wandb_args:
        if "name" not in args.wandb_args:
            name = f"{args.model}_{args.model_args}_{utils.get_datetime_str(timezone=args.timezone)}"
            name = utils.sanitize_long_string(name)
            args.wandb_args += f",name={name}"
        wandb_logger = WandbLogger(**simple_parse_args_string(args.wandb_args))

    # Replace Loguru handlers and include module, function, and line in each message.
    eval_logger.remove()
    log_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
        "<level>{message}</level>"
    )
    eval_logger.add(sys.stdout, colorize=True, level=args.verbosity, format=log_format)
    eval_logger.info(f"Verbosity set to {args.verbosity}")
    os.environ["VERBOSITY"] = args.verbosity

    # Expand YAML mappings into independent argument namespaces. Without --config,
    # run the single CLI configuration. YAML keys override existing namespace values.
    args_list = []
    results_list = []
    if args.config:
        if not os.path.exists(args.config):
            raise ValueError(f"Config file does not exist: {args.config}")

        with open(args.config, "r") as file:
            config_args = yaml.safe_load(file)
        config_args = [config_args] if type(config_args) != list else config_args
        for config in config_args:
            args_copy = argparse.Namespace(**vars(args))
            for key, value in config.items():
                setattr(args_copy, key, value)
            args_list.append(args_copy)
    else:
        args_list.append(args)

    # Reuse an initialized torch.distributed context. Otherwise create an Accelerator
    # with an extended process-group timeout and determine the main process.
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        accelerator = None
        is_main_process = torch.distributed.get_rank() == 0
    else:
        kwargs_handler = InitProcessGroupKwargs(
            timeout=datetime.timedelta(seconds=60000)
        )
        accelerator = Accelerator(kwargs_handlers=[kwargs_handler])
        if accelerator.is_main_process:
            is_main_process = True
        else:
            is_main_process = False

    # Evaluate configurations in order. Synchronize ranks before optional W&B logging.
    # In non-DEBUG mode, exceptions are logged and later configurations still run;
    # this handler does not re-raise them or set a failing process exit status.
    for args in args_list:
        try:
            results, samples = cli_evaluate_single(args)
            results_list.append(results)

            if accelerator:
                accelerator.wait_for_everyone()
            elif (
                torch.distributed.is_available() and torch.distributed.is_initialized()
            ):
                torch.distributed.barrier()
            if is_main_process and args.wandb_args:
                try:
                    wandb_logger.post_init(results)
                    wandb_logger.log_eval_result()
                    if args.wandb_log_samples and samples is not None:
                        wandb_logger.log_eval_samples(samples)
                except Exception as e:
                    eval_logger.info(f"Logging to Weights and Biases failed due to {e}")

        except Exception as e:
            if args.verbosity == "DEBUG":
                raise e
            else:
                traceback.print_exc()
                eval_logger.error(
                    f"Error during evaluation: {e}. Please set `--verbosity=DEBUG` to get more information."
                )
                results_list.append(None)

    # Render only configurations with results; failed runs and non-reporting ranks
    # contribute None and are omitted from the console tables.
    for args, results in zip(args_list, results_list):
        # cli_evaluate will return none if the process is not the main process (rank 0)
        if results is not None:
            print(
                f"{args.model} ({args.model_args}), gen_kwargs: ({args.gen_kwargs}), limit: {args.limit}, num_fewshot: {args.num_fewshot}, "
                f"batch_size: {args.batch_size}"
            )
            print(make_table(results))
            if "groups" in results:
                print(make_table(results, "groups"))

    # Finish the optional tracking run after all evaluation configurations.
    if args.wandb_args:
        wandb_logger.run.finish()


def cli_evaluate_single(args: Union[argparse.Namespace, None] = None) -> None:
    """Prepare tasks and execute one evaluation configuration.

    Validate logging/prompt options, resolve task definitions, invoke the shared
    evaluator, and persist aggregate metrics and optional per-document outputs.
    Return (results, samples), or (None, None) on a non-reporting process."""

    # Split the original task selector for reference; actual task resolution follows below.
    selected_task_list = args.tasks.split(",") if args.tasks else None

    if args.include_path is not None:
        eval_logger.info(f"Including path: {args.include_path}")

    # Initialize task discovery with the external task path supplied by the caller.
    task_manager = TaskManager(
        args.verbosity, include_path=args.include_path, model_name=args.model
    )

    # Pass the output path and optional HF_TOKEN to the evaluation tracker.
    if args.output_path:
        args.hf_hub_log_args += f",output_path={args.output_path}"
    if os.environ.get("HF_TOKEN", None):
        args.hf_hub_log_args += f",token={os.environ.get('HF_TOKEN')}"

    evaluation_tracker_args = simple_parse_args_string(args.hf_hub_log_args)
    eval_logger.info(f"Evaluation tracker args: {evaluation_tracker_args}")

    evaluation_tracker = EvaluationTracker(**evaluation_tracker_args)

    # Retain the legacy option while directing users to persistent sample logging.
    if args.write_out:
        eval_logger.warning(
            "DEPRECATION WARNING: --write_out is deprecated and will be removed in v0.5.0. "
            "For debugging and analysis, use --log_samples instead, which saves all model "
            "outputs to files without impacting performance. The --write_out flag only prints "
            "the first few documents to console and provides limited debugging value."
        )

    # Prediction-only mode requires sample artifacts and therefore an output path.
    if args.predict_only:
        args.log_samples = True
    if (args.log_samples or args.predict_only) and not args.output_path:
        raise ValueError(
            "Specify --output_path if providing --log_samples or --predict_only"
        )

    # Multi-turn few-shot prompts require both a chat template and positive shot count.
    if args.fewshot_as_multiturn and args.apply_chat_template is False:
        raise ValueError(
            "If fewshot_as_multiturn is set, apply_chat_template must be set to True."
        )

    if (
        args.num_fewshot is None or args.num_fewshot == 0
    ) and args.fewshot_as_multiturn:
        raise ValueError(
            "If fewshot_as_multiturn is set, num_fewshot must be greater than 0."
        )

    if args.include_path is not None:
        eval_logger.info(f"Including path: {args.include_path}")

    # Uploading per-document artifacts requires collecting them during evaluation.
    if "push_samples_to_hub" in evaluation_tracker_args and not args.log_samples:
        eval_logger.warning(
            "Pushing samples to the Hub requires --log_samples to be set. Samples will not be pushed to the Hub."
        )

    if args.limit:
        eval_logger.warning(
            " --limit SHOULD ONLY BE USED FOR TESTING."
            "REAL METRICS SHOULD NOT BE COMPUTED USING LIMIT."
        )

    # Append plugin task locations to args.include_path for downstream use.
    # The TaskManager above has already been constructed at this point.
    if os.environ.get("LMMS_EVAL_PLUGINS", None):
        args.include_path = [args.include_path] if args.include_path else []
        for plugin in os.environ["LMMS_EVAL_PLUGINS"].split(","):
            package_tasks_location = importlib.util.find_spec(
                f"{plugin}.tasks"
            ).submodule_search_locations[0]
            args.include_path.append(package_tasks_location)

    # Handle task-listing commands without loading a model. Otherwise resolve task names,
    # wildcards, directories of YAML files, or explicitly supplied task YAML paths.
    if args.tasks is None:
        eval_logger.error("Need to specify task to evaluate.")
        sys.exit()
    elif args.tasks == "list":
        eval_logger.info(
            "Available Tasks:\n - {}".format(
                f"\n - ".join(sorted(task_manager.all_tasks))
            )
        )
        sys.exit()
    elif args.tasks == "list_groups":
        eval_logger.info(
            task_manager.list_all_tasks(list_subtasks=False, list_tags=False)
        )
        sys.exit()
    elif args.tasks == "list_tags":
        eval_logger.info(
            task_manager.list_all_tasks(list_groups=False, list_subtasks=False)
        )
        sys.exit()
    elif args.tasks == "list_subtasks":
        eval_logger.info(
            task_manager.list_all_tasks(list_groups=False, list_tags=False)
        )
        sys.exit()
    else:
        if os.path.isdir(args.tasks):
            import glob

            task_names = []
            yaml_path = os.path.join(args.tasks, "*.yaml")
            for yaml_file in glob.glob(yaml_path):
                config = utils.load_yaml_config(yaml_file)
                task_names.append(config)
        else:
            task_list = args.tasks.split(",")
            task_names = task_manager.match_tasks(task_list)
            for task in [task for task in task_list if task not in task_names]:
                if os.path.isfile(task):
                    config = utils.load_yaml_config(task)
                    task_names.append(config)
            task_missing = [
                task for task in task_list if task not in task_names and "*" not in task
            ]  # we don't want errors if a wildcard ("*") task name was used

            if task_missing:
                missing = ", ".join(task_missing)
                eval_logger.error(
                    f"Tasks were not found: {missing}\n"
                    f"{utils.SPACING}Try `lmms-eval --tasks list` for list of available tasks",
                )
                raise ValueError(
                    f"Tasks not found: {missing}. Try `lmms-eval --tasks {{list_groups,list_subtasks,list_tags,list}}` to list out all available names for task groupings; only (sub)tasks; tags; or all of the above, or pass '--verbosity DEBUG' to troubleshoot task registration issues."
                )

    eval_logger.info(f"Selected Tasks: {task_names}")
    # Translate the CLI cache policy into evaluator keyword arguments and use
    # one timestamp for this configuration's saved artifacts.
    request_caching_args = request_caching_arg_to_dict(
        cache_requests=args.cache_requests
    )
    datetime_str = utils.get_datetime_str(timezone=args.timezone)

    # Delegate model construction, request generation, inference, and metric aggregation
    # to the shared evaluator. For --model relay, the registered ReLay adapter is used.
    results = evaluator.simple_evaluate(
        model=args.model,
        model_args=args.model_args,
        tasks=task_names,
        num_fewshot=args.num_fewshot,
        batch_size=args.batch_size,
        max_batch_size=args.max_batch_size,
        device=args.device,
        use_cache=args.use_cache,
        limit=args.limit,
        check_integrity=args.check_integrity,
        write_out=args.write_out,
        log_samples=args.log_samples,
        evaluation_tracker=evaluation_tracker,
        system_instruction=args.system_instruction,
        apply_chat_template=args.apply_chat_template,
        fewshot_as_multiturn=args.fewshot_as_multiturn,
        gen_kwargs=args.gen_kwargs,
        task_manager=task_manager,
        verbosity=args.verbosity,
        predict_only=args.predict_only,
        random_seed=args.seed[0],
        numpy_random_seed=args.seed[1],
        torch_random_seed=args.seed[2],
        fewshot_random_seed=args.seed[3],
        cli_args=args,
        datetime_str=datetime_str,
        distributed_executor_backend="torchrun"
        if (torch.distributed.is_available() and torch.distributed.is_initialized())
        else "accelerate",
        force_simple=args.force_simple,
        launcher_args=args.launcher_args,
        **request_caching_args,
    )

    # Only a process receiving a result dictionary writes aggregate/sample artifacts.
    # Other ranks return (None, None). Keep samples separate from aggregate metrics.
    if results is not None:
        if args.log_samples:
            samples = results.pop("samples")
        else:
            samples = None
        dumped = json.dumps(results, indent=4, default=_handle_non_serializable)
        if args.show_config:
            print(dumped)

        batch_sizes = ",".join(map(str, results["config"]["batch_sizes"]))

        evaluation_tracker.save_results_aggregated(
            results=results,
            samples=samples if args.log_samples else None,
            datetime_str=datetime_str,
        )

        if args.log_samples:
            for task_name, config in results["configs"].items():
                evaluation_tracker.save_results_samples(
                    task_name=task_name, samples=samples[task_name]
                )

        if (
            evaluation_tracker.push_results_to_hub
            or evaluation_tracker.push_samples_to_hub
        ):
            evaluation_tracker.recreate_metadata_card()

        return results, samples
    return None, None


def print_results(args, results):
    """Print a run summary and task/group tables for callers using this helper."""
    print(
        f"{args.model} ({args.model_args}),\ngen_kwargs: ({args.gen_kwargs}),\nlimit: {args.limit},\nnum_fewshot: {args.num_fewshot},\nbatch_size: {args.batch_size}"
    )
    print(evaluator.make_table(results))
    if "groups" in results:
        print(evaluator.make_table(results, "groups"))


if __name__ == "__main__":
    # Run the CLI orchestrator when invoked as `python -m lmms_eval`.
    cli_evaluate()
