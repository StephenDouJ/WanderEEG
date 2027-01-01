"""Fold-local intermediate results. A worker fits exactly one fold at a time."""

from importlib import import_module
from functools import lru_cache
from contextvars import ContextVar
from contextlib import contextmanager

current = ContextVar("current")


@lru_cache(None)
def load(name):
    return import_module("." + name, __package__)


class Outputs(dict):
    @property
    def files(self):
        return self.keys()


@contextmanager
def stage(name):
    """Inputs from already fitted ancestors in this fold only."""
    yield current.get()[name]
