"""Small external contract; official model mechanics stay in their own adapters."""
from time import perf_counter
import numpy as np
import torch


class TrackingResult:
    def __init__(self, masks, initialization_s, propagation_s, settings):
        self.masks = masks
        self.initialization_s = initialization_s
        self.propagation_s = propagation_s
        self.settings = settings


def clock_start():
    torch.cuda.synchronize()
    return perf_counter()


def clock_end(start):
    torch.cuda.synchronize()
    return perf_counter() - start


def checked_binary(mask, shape):
    array = np.asarray(mask)
    if array.shape != tuple(shape):
        raise RuntimeError(f"Mask shape {array.shape} != source {shape}")
    return array.astype(bool).astype(np.uint8) * 255
