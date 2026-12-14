"""Compatibility entry point for the original observational benchmark."""
from .functions import interpret
from .structure import conditional, structure


def discover(x, threshold=.005):
    graph = structure(*conditional(x), threshold=threshold)
    return dict(graph, **interpret(graph))
