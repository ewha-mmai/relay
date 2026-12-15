"""Single-request adapter used by ReLay; no evaluator or other model registry."""

from dataclasses import dataclass
from types import SimpleNamespace


@dataclass
class Instance:
    args: tuple


class _CacheHook:
    def add_partial(self, *args, **kwargs):
        pass


class lmms:
    def __init__(self):
        self._rank = 0
        self._world_size = 1
        self.task_dict = {}
        self.cache_hook = _CacheHook()


class _SingleRequestCollator:
    def __init__(self, requests, *args, **kwargs):
        if len(requests) != 1:
            raise ValueError("ReLay standalone runner supports one request at a time")
        self.requests = list(requests)

    def get_batched(self, n=1, batch_fn=None):
        if n != 1:
            raise ValueError("batch_size must be 1")
        yield self.requests

    def get_original(self, values):
        return values


utils = SimpleNamespace(Collator=_SingleRequestCollator)


def register_model(*names):
    return lambda cls: cls
