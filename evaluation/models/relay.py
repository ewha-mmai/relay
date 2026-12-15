"""Connect lmms-eval requests to ReLay's condition-level generation runtime.

The adapter runs the prepared condition once, then serves predictions from durable
per-document records in the order requested by lmms-eval. Model loading and actual
inference are delegated to evaluation.condition.run_documents.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model

from evaluation.common import clean_environment, document_records, runtime_read
from evaluation.condition import run_documents


# Register the adapter under the CLI model name used by --model relay.
@register_model("relay")
class ReLay(lmms):
    """Expose single-round ReLay predictions through the lmms model interface."""

    def __init__(self, batch_size=1, **kwargs):
        """Read worker-specific condition metadata without loading model weights.

        The shell worker sets RELAY_LMMS_CONDITION to the condition.json produced
        by evaluation.plan --prepare. Additional framework keyword arguments are
        accepted for interface compatibility but are not consumed here.
        """
        super().__init__()
        if int(batch_size) != 1:
            raise ValueError("ReLay requires batch_size=1")

        # The prepared metadata contains the task, model, R profile, input/output
        # paths, and optional model/cache settings used by the condition runtime.
        condition = Path(os.environ["RELAY_LMMS_CONDITION"])
        self.args = SimpleNamespace(**json.loads(condition.read_text()))
        self.args.output = Path(self.args.output)

        # Mark generation complete only after run_documents reports success.
        # This is an in-memory guard for this adapter instance; durable resume
        # and failed-document handling are responsibilities of the runtime.
        self._generated = False
        self._batch_size = 1

    @property
    def batch_size(self):
        """Report the single-document batch size required by this adapter."""
        return 1

    def loglikelihood(self, requests):
        """Reject likelihood scoring: this adapter supports generated answers only."""
        raise NotImplementedError("ReLay supports generate_until only")

    def generate_until_multi_round(self, requests):
        """Reject multi-round requests; the evaluation protocol uses single-round MCQ."""
        raise NotImplementedError("ReLay uses single-round MCQ evaluation")

    def generate_until(self, requests):
        """Run the condition if needed and return predictions in request order.

        The first call delegates the entire prepared document partition to the
        runtime, rather than evaluating only the incoming request list. Later
        calls read the saved records without rerunning a successful condition.
        Runtime failures and incomplete document records raise errors instead of
        being converted into empty or apparently successful model responses.
        """
        if not self._generated:
            # Remove inherited experiment-specific environment settings before
            # the runtime applies this condition's configuration. This updates
            # the current process environment; it is not a temporary context.
            env = clean_environment()
            os.environ.clear()
            os.environ.update(env)

            if run_documents(self.args):
                # Prefer a document failure for the exception detail. If none is
                # available, fall back to separately recorded model-initialization
                # evidence. runtime_read also supports legacy evidence locations.
                evidence = runtime_read(self.args.output, "initialization_failure.json")
                detail = next(
                    (
                        row
                        for row in document_records(self.args.output)
                        if row.get("state") == "failed"
                    ),
                    {},
                )
                evidence_path = runtime_read(self.args.output, "progress.json")
                if not detail and evidence.exists():
                    detail = json.loads(evidence.read_text())
                    evidence_path = evidence
                error = detail.get("error")
                if not error:
                    lines = detail.get("traceback", "").strip().splitlines()
                    error = lines[-1] if lines else "see original traceback"
                raise RuntimeError(
                    f"ReLay condition failed: {error}; "
                    f"evidence: {evidence_path}"
                )
            self._generated = True

        # Reload durable records for each call and index them by question ID.
        # Request order can differ from the order in which documents were run.
        records = {
            row["question_id"]: row for row in document_records(self.args.output)
        }
        responses = []
        for request in requests:
            # lmms-eval request arguments contain prompt, generation options,
            # visual callback, document index, task name, and dataset split.
            # Only the last three fields are needed to recover the document ID.
            _, _, _, doc_id, task, split = request.args
            document = self.task_dict[task][split][doc_id]
            qid = str(document["question_id"])
            row = records[qid]

            # Only completed records may supply answers. Missing records already
            # raise at lookup; failed/pending records raise explicitly here.
            if row["state"] != "completed":
                raise RuntimeError(f"Incomplete ReLay document: {qid}")
            responses.append(row["prediction"])
        return responses
