"""Three-level orthonormal periodized db2 in PyWavelets' packed layout.

The polyphase input samples for coefficient j are 2j+2, 2j+1,
2j, 2j-1. The inverse uses the transpose of that analysis operation.
"""
import ctypes
from pathlib import Path
import sys

import numpy as np

LOW = np.array([-.12940952255126037, .2241438680420134,
                .8365163037378079, .48296291314453416])
HIGH = np.array([-.48296291314453416, .8365163037378079,
                 -.2241438680420134, -.12940952255126037])


def split(values, axis):
    values = np.moveaxis(values, axis, -1)
    even, odd = values[..., ::2], values[..., 1::2]
    next_even = np.roll(even, -1, axis=-1)
    prev_odd = np.roll(odd, 1, axis=-1)
    samples = (next_even, odd, even, prev_odd)
    low = sum(c * x for c, x in zip(LOW, samples))
    high = sum(c * x for c, x in zip(HIGH, samples))
    return np.moveaxis(low, -1, axis), np.moveaxis(high, -1, axis)


def merge(low, high, axis):
    low, high = (np.moveaxis(x, axis, -1) for x in (low, high))
    even = LOW[2] * low + HIGH[2] * high
    even += np.roll(LOW[0] * low + HIGH[0] * high, 1, axis=-1)
    odd = LOW[1] * low + HIGH[1] * high
    odd += np.roll(LOW[3] * low + HIGH[3] * high, -1, axis=-1)
    out = np.empty((*low.shape[:-1], 2 * low.shape[-1]), dtype=low.dtype)
    out[..., ::2], out[..., 1::2] = even, odd
    return np.moveaxis(out, -1, axis)


def packed_slices(shape):
    levels = []
    for level in (3, 2, 1):
        h, w = (n // 2**level for n in shape)
        levels.append({
            "ad": (slice(None, h), slice(w, 2*w)),
            "da": (slice(h, 2*h), slice(None, w)),
            "dd": (slice(h, 2*h), slice(w, 2*w)),
        })
    return [(slice(None, shape[0]//8), slice(None, shape[1]//8)), *levels]


class PeriodizedDB2:
    def __init__(self, shape):
        if any(n % 8 for n in shape):
            raise ValueError("The image dimensions must be divisible by eight.")
        self.slices = packed_slices(shape)
        suffix = "dll" if sys.platform == "win32" else ("dylib" if sys.platform == "darwin" else "so")
        library = Path(__file__).with_name(f"db2_native.{suffix}")
        self.native = ctypes.CDLL(str(library)) if library.is_file() else None
        if self.native is not None:
            buffer = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
            for transform in (self.native.db2_analyze, self.native.db2_synthesize):
                transform.argtypes = [buffer, buffer, buffer, ctypes.c_size_t, ctypes.c_size_t]
                transform.restype = None
            self.temporary = np.empty(shape)
            self.backend = "C polyphase"
            self.pywt = None
            return
        try:
            import pywt
        except (ImportError, OSError):
            pywt = None
        self.pywt = pywt
        self.backend = "PyWavelets" if self.pywt is not None else "NumPy polyphase"

    def native_transform(self, transform, values):
        values = np.ascontiguousarray(values, dtype=np.float64)
        output = np.empty_like(values)
        transform(values, output, self.temporary, *values.shape)
        return output

    def analysis(self, image):
        if self.native is not None:
            return self.native_transform(self.native.db2_analyze, image)
        if self.pywt is not None:
            return self.pywt.coeffs_to_array(self.pywt.wavedec2(
                image, "db2", mode="periodization", level=3))[0]
        packed = np.empty_like(image)
        remaining = image
        for positions in reversed(self.slices[1:]):
            low, high = split(remaining, -1)
            remaining, packed[positions["da"]] = split(low, -2)
            packed[positions["ad"]], packed[positions["dd"]] = split(high, -2)
        packed[self.slices[0]] = remaining
        return packed

    def synthesis(self, packed):
        if self.native is not None:
            return self.native_transform(self.native.db2_synthesize, packed)
        if self.pywt is not None:
            return self.pywt.waverec2(self.pywt.array_to_coeffs(
                packed, self.slices, output_format="wavedec2"),
                "db2", mode="periodization")
        remaining = packed[self.slices[0]]
        for positions in self.slices[1:]:
            low = merge(remaining, packed[positions["da"]], -2)
            high = merge(packed[positions["ad"]], packed[positions["dd"]], -2)
            remaining = merge(low, high, -1)
        return remaining
