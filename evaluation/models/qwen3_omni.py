"""ReLay-only Qwen3 wrapper using the shared evaluation pipeline."""

import os

from transformers import Qwen3OmniMoeProcessor

from evaluation.models.relay_compat import register_model
from relay.optimizations.moe_routing_exact import install as install_moe
from relay.runtime.qwen3.adapter import model_class

from .qwen_omni_common import QwenOmniEvaluation


# Register the Qwen3 wrapper while reusing the shared evaluation pipeline.
# Overridden hooks below select Qwen3 model, processor, and runtime components.
@register_model("qwen3_omni")
class Qwen3_Omni(QwenOmniEvaluation):
    supported_ratios = (25, 15, 10)

    # Validate the requested method, supply 30B-specific defaults, and let the
    # shared runtime initialize the model before installing method-specific extensions.
    def __init__(
        self,
        pretrained="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        method="relay",
        ratio=None,
        **kwargs,
    ):
        from relay.core import canonical_method

        method = canonical_method(method)
        if method != "relay":
            raise ValueError("Qwen3-Omni supports method=relay only")
        if ratio is not None and ratio not in self.supported_ratios:
            raise ValueError("Supported ReLay profiles: R25, R15, R10")
        self.evaluation_ratio = ratio
        # Preserve explicit caller settings while supplying 30B ReLay defaults.
        kwargs.setdefault(
            "RELAY_PRIOR_PATH",
            "configs/priors/avskills_modality_matrix_946_30b.json",
        )
        super().__init__(pretrained=pretrained, method=method, **kwargs)
        # Released 30B profiles enable exact MoE routing after model construction.
        # A separate environment flag enables comparison with the original forward.
        if os.environ.get("OMNI_MOE_ROUTING_EXACT") == "1":
            install_moe(
                self._model, verify=os.environ.get("OMNI_MOE_ROUTING_VERIFY") == "1"
            )

    # Always use the pinned ReLay backbone. Other compression-method adapters
    # and full-token baseline model selection are not part of this wrapper.
    def _generation_model_class(self):
        # Reject incompatible legacy flags instead of silently changing their meaning.
        if os.environ.get("OMNI_QWEN3_SHARED_ENCODER") == "1":
            raise ValueError("Shared encoder opt-in is unsupported for ReLay")
        if os.environ.get("OMNI_FULLTOKEN_ENCODER_SCORES") == "1":
            raise ValueError("Shared full-token cache path is unsupported for ReLay")

        return model_class()

    # Qwen3 requires its matching multimodal processor despite inheriting the
    # surrounding evaluation and generation workflow from the shared runtime.
    def _processor_class(self):
        return Qwen3OmniMoeProcessor

    # Optionally pass a model-loading memory budget for logical CUDA device 0
    # plus a CPU allowance. Device visibility is determined by the shell worker.
    def _model_load_options(self):
        budget = os.environ.get("QWEN3_GPU_MEMORY_GIB")
        if not budget:
            return {}
        return {"max_memory": {0: f"{int(budget)}GiB", "cpu": "180GiB"}}
