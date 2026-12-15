"""Qwen2.5-Omni-7B entry point for ReLay R25/R15/R10 evaluation.

Task budgets and sampling settings come from config_qwen25_7b.yaml.
"""

from evaluation.models.relay_compat import register_model

from .qwen_omni_common import QwenOmniEvaluation


@register_model("qwen2_5_omni")
class Qwen2_5_Omni(QwenOmniEvaluation):
    supported_ratios = (25, 15, 10)

    def __init__(
        self,
        pretrained="Qwen/Qwen2.5-Omni-7B",
        method="relay",
        ratio=None,
        **kwargs,
    ):
        from relay.core import canonical_method

        method = canonical_method(method)
        if method != "relay":
            raise ValueError("Qwen2.5-Omni-7B supports method=relay only")
        if ratio is not None and ratio not in self.supported_ratios:
            raise ValueError("Supported ReLay profiles: R25, R15, R10")
        self.evaluation_ratio = ratio
        super().__init__(pretrained=pretrained, method=method, **kwargs)
