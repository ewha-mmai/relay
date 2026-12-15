"""ReLay model generation and durable per-document records, used by lmms-eval."""
import fcntl
import hashlib
import json
import traceback
from pathlib import Path
from relay.paths import ROOT
from relay.config import profile, MODEL_REVISIONS
from evaluation.common import (
    compatible_identity,
    document_records,
    load_docs,
    preserve_records,
    runtime_dir,
    runtime_read,
    save,
    save_document,
    setup,
    summary,
    validate_refs,
)


# Import the Qwen backend only when needed, keeping heavyweight runtime imports
# out of module initialization. This wrapper is also patched by CPU-only tests.
def qwen_backend(*args, **kwargs):
    from evaluation.backends import qwen_backend as implementation
    return implementation(*args, **kwargs)


# Lazily load the separate OmniVinci backend for the 9B model.
def omnivinci_backend(*args, **kwargs):
    from evaluation.backends import omnivinci_backend as implementation
    return implementation(*args, **kwargs)


# Execute one prepared condition. Return 0 for completed results and 1 for
# recorded runtime failures; prerequisite/configuration errors propagate to callers.
def run_documents(args):
    # Initialize the evaluation environment and create separate directories for
    # user-facing outputs and durable internal state.
    setup()
    folder = Path(args.output).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    internal = runtime_dir(folder)
    internal.mkdir(parents=True, exist_ok=True)
    # Hold an exclusive, nonblocking lock for this output identity. A second
    # worker targeting the same state fails rather than duplicating live work.
    with (internal / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Load the original manifest before selecting this worker's partition.
        # Apply the optional document limit before sharding.
        docs = load_docs(args.documents, args.task)
        if args.limit:
            docs = docs[:args.limit]
        config = profile(args.model, args.ratio, args.task, config_path=getattr(args, 'config', None))
        # For full runs, verify document count and the sorted-ID hash against the
        # audited release manifest. Limited smoke runs bypass this full-set check.
        provenance = ROOT / 'release_provenance.json'
        if args.limit is None and provenance.exists() and config.get('budget_mode') != 'fixed':
            expected = json.loads(provenance.read_text())[args.model][str(args.ratio)][args.task]
            ids_hash = hashlib.sha256(json.dumps(sorted((d['question_id'] for d in docs))).encode()).hexdigest()
            if len(docs) != expected['n'] or ids_hash != expected['question_ids_sha256']:
                raise ValueError('Benchmark IDs differ from the audited full evaluation; verify annotations/IDs or use --limit for a smoke test')
        # Resolve the model/task/R profile and check all referenced inputs before
        # attempting model initialization or recording any document failures.
        validate_refs(config, docs)
        for doc in docs:
            if not Path(doc['video']).is_file():
                raise FileNotFoundError(doc['video'])
        # Bind resume state to the manifest contents, profile, model revision,
        # optional cache, and shard coordinates to prevent mixing incompatible runs.
        identity = dict(
            model=args.model,
            ratio=args.ratio,
            task=args.task,
            documents_sha256=hashlib.sha256(
                Path(args.documents).read_bytes()
            ).hexdigest(),
            limit=args.limit,
            model_path=args.model_path,
            profile=config,
            model_revision=MODEL_REVISIONS[args.model],
        )
        if getattr(args, 'encoder_cache', None):
            identity['encoder_cache'] = dict(path=args.encoder_cache, mode=args.encoder_cache_mode)
        count = getattr(args, 'num_shards', 1)
        index = getattr(args, 'shard_index', 0)
        if count < 1 or not 0 <= index < count:
            raise ValueError('Invalid shard assignment')
        if count > 1:
            identity['sharding'] = dict(count=count, index=index)
        # Accept only an identical or explicitly compatible previous identity.
        # Archive the old identity once when migrating a compatible reference layout.
        identity_path = internal / 'run_config.json'
        previous = runtime_read(folder, 'run_config.json')
        if previous.exists():
            old_identity = json.loads(previous.read_text())
            if old_identity != identity:
                if not compatible_identity(old_identity, identity):
                    raise ValueError('Output folder belongs to a different configuration; choose a new --output')
                archive = internal / 'run_config.before_reference_relayout.json'
                if not archive.exists():
                    save(archive, old_identity)
        save(identity_path, identity)
        # Assign disjoint round-robin document partitions across workers. Existing
        # records are retained, including failures; only unseen IDs become pending.
        docs = docs[index::count]
        pending = []
        rows = []
        existing = {row['question_id']: row for row in document_records(folder)}
        for doc in docs:
            if doc['question_id'] in existing:
                rows.append(existing[doc['question_id']])
            else:
                pending.append(doc)
        # Persist this partition's prior records before considering new inference.
        preserve_records(folder, rows)
        # A recorded incomplete/failed document blocks this condition on resume.
        # Restarting this controller never silently retries a failed document.
        if any((r['state'] != 'completed' for r in rows)):
            save(folder / 'summary.json', summary(rows))
            return 1
        # Initialize the model only when unseen documents remain. Initialization
        # failures are stored separately because no document has been attempted.
        if pending:
            try:
                infer = (
                    omnivinci_backend(args, folder, config)
                    if args.model == '9b'
                    else qwen_backend(args, config, folder)
                )
            except Exception as error:
                save(internal / 'initialization_failure.json', dict(state='failed', error=str(error), traceback=traceback.format_exc()))
                return 1
            # Evaluate documents sequentially. Save each result immediately so
            # successful predictions and original failure evidence survive restart.
            for doc in pending:
                record = dict(question_id=doc['question_id'], category=doc.get('category', 'unknown'))
                try:
                    prediction, score, extra = infer(doc)
                    record.update(state='completed', prediction=prediction, score=score, **extra)
                # Preserve the document ID, original exception, and traceback.
                # Stop this condition at the first unresolved failure, including OOM;
                # do not retry it or advance to another document in this invocation.
                except Exception as error:
                    record.update(state='failed', error=str(error), traceback=traceback.format_exc(), retry=False)
                    save_document(folder, record)
                    rows.append(record)
                    save(folder / 'summary.json', summary(rows))
                    return 1
                save_document(folder, record)
                rows.append(record)
        # Summarize all retained and newly completed records for this partition.
        # A success exit code requires the summary itself to report completion.
        result = summary(rows)
        save(folder / 'summary.json', result)
        return 0 if result['state'] == 'completed' else 1
