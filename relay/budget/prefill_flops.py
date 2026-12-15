"""MAD=1 theoretical decoder prefill cost, excluding selection/encoders."""

import math
import os


def layer_flops(s, d, intermediate, heads, kv_heads):
    kv = d / heads * kv_heads
    return 2 * s * d * d + 2 * s * d * kv + 2 * s * s * d + 3 * s * d * intermediate


class PrefillFlopsCapture:
    def __init__(self, thinker):
        self.thinker = thinker
        self.lengths = {}
        self.head_shape = None
        self.handles = []
        for index, layer in enumerate(thinker.model.layers):

            def capture(module, args, kwargs, index=index):
                if index in self.lengths:
                    return
                hidden = args[0] if args else kwargs.get("hidden_states")
                if hidden is not None:
                    self.lengths[index] = (int(hidden.shape[0]), int(hidden.shape[1]))

            self.handles.append(
                layer.register_forward_pre_hook(capture, with_kwargs=True)
            )

        def capture_head(module, args):
            if self.head_shape is None and args:
                self.head_shape = tuple(args[0].shape)

        self.handles.append(thinker.lm_head.register_forward_pre_hook(capture_head))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def result(self):
        config = getattr(self.thinker.config, "text_config", self.thinker.model.config)
        depth = len(self.thinker.model.layers)
        if len(self.lengths) != depth or self.head_shape is None:
            return {}
        if getattr(config, "model_type", "").startswith("qwen3_omni"):
            if (
                getattr(self.thinker.model, "_omni_llm_owned_decoder", False)
                or os.environ.get("OMNI_QWEN3_ACTIVE_EXPERT_FLOPS") == "1"
            ):
                from relay.budget.moe import COST_DEFINITION, decoder_cost

                lengths = [self.lengths[i][1] for i in range(depth)]
                return {
                    "llm_prefill_tflops": decoder_cost(config, lengths, 1) / 1e12,
                    "llm_prefill_flops_definition": COST_DEFINITION,
                    "llm_prefill_layer_input_lengths": lengths,
                }
            # Historical baselines retain their original reporting convention.
            return {}
        d = config.hidden_size
        total = sum(
            batch
            * layer_flops(
                s,
                d,
                config.intermediate_size,
                config.num_attention_heads,
                config.num_key_value_heads,
            )
            for batch, s in self.lengths.values()
        )
        total += math.prod(self.head_shape[:-1]) * d * self.thinker.lm_head.out_features
        return {
            "llm_prefill_tflops": total / 1e12,
            "llm_prefill_flops_definition": "MAD=1; decoder+lm_head; summary included; encoders/selection/bypass overhead excluded",
            "llm_prefill_layer_input_lengths": [
                self.lengths[i][1] for i in range(depth)
            ],
        }
