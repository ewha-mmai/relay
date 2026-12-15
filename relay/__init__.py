"""ReLay: model installation, pre-LLM selection and inner-LLM token reuse.

Heavy model dependencies are imported only when ReLay is installed on a model.
"""

from dataclasses import dataclass, field, replace
from typing import Any
from .paths import ROOT

__version__ = "0.3.0"


@dataclass
class ReLayConfig:
    """Installation options; evaluated R/task budgets live in relay/yaml/."""

    method: str = "relay"
    prior_path: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)

    def runtime_options(self):
        options = dict(self.parameters)
        if self.prior_path is not None:
            options["prior_path"] = self.prior_path
        return options


def relay(model, config: ReLayConfig | None = None):
    """Install ReLay on a fresh Qwen2.5/Qwen3 model and return that model.

    Native OmniVinci uses runtime.omnivinci.adapter.run_packed with YAML budget
    settings or frozen document evidence, rather than Qwen thinker hooks.
    """
    config = ReLayConfig() if config is None else config
    if not isinstance(config, ReLayConfig):
        raise TypeError("config must be a ReLayConfig")
    thinker = getattr(model, "thinker", None)
    decoder = getattr(thinker, "model", None)
    layers = getattr(decoder, "layers", ())
    if len(layers) not in (28, 48):
        raise NotImplementedError(
            "ReLay thinker hooks require a 28-layer Qwen2.5 or 48-layer Qwen3 model"
        )
    from .core import canonical_method, get_method

    method = canonical_method(config.method)
    if method != "relay":
        raise ValueError("The released runtime requires method=relay")
    config = replace(config, method=method)
    result = get_method(method).configure_model(model, config.runtime_options())
    thinker.relay_config = config
    return result


def profile(model, ratio, task):
    """Read the frozen model/task profile from relay/yaml/."""
    from .config import profile as load_profile

    return load_profile(model, ratio, task)


__all__ = ["ROOT", "ReLayConfig", "relay", "profile"]


# Compatibility for older callers; implementations live only in relay.core.
def _install_legacy_import_aliases():
    import sys
    from types import ModuleType
    from importlib import import_module

    def load(name):
        return getattr(import_module("relay.core"), name)

    for suffix in ("methods", "methods.registry", "methods.core", "methods.interface"):
        name = __name__ + "." + suffix
        module = ModuleType(name)
        module.__getattr__ = load
        if suffix == "methods":
            module.__path__ = []
        sys.modules.setdefault(name, module)


_install_legacy_import_aliases()
del _install_legacy_import_aliases
