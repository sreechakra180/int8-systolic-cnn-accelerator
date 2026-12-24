"""Integer reference model: exact arithmetic written from the definitions, not from the RTL structure."""
import pathlib
import numpy as np

N = 8


def requant(acc, bias, mult, shift, relu):
    """floor((acc + bias) * mult / 2^shift + 1/2), clamped. Exact in int64: |x| < 2^33, mult < 2^16."""
    x = (np.asarray(acc, np.int64) + bias) * mult
    y = np.floor_divide(2 * x + (np.int64(1) << np.asarray(shift, np.int64)), np.int64(2) << np.asarray(shift, np.int64))
    return np.clip(y, 0 if relu else -128, 127)


def matmul(a, b, bias, mult, shift, relu):
    return requant(np.asarray(a, np.int64) @ np.asarray(b, np.int64), bias, mult, shift, relu)


def fixed_point(real):
    """real = mult * 2^-shift with mult normalized to 16 bits."""
    shift = 15 - int(np.floor(np.log2(real)))
    mult = int(round(real * 2.0**shift))
    if mult == 1 << 16:
        mult, shift = mult >> 1, shift - 1
    assert 1 <= shift <= 47 and 0 < mult < 1 << 16
    return mult, shift


def windows(x):
    """NCHW int array -> (pixels, 9*C) matrix of 3x3 windows with zero padding, pixels in N, H, W order."""
    p = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    w = np.lib.stride_tricks.sliding_window_view(p, (3, 3), axis=(2, 3))      # N C H W 3 3
    return w.transpose(0, 2, 3, 1, 4, 5).reshape(-1, 9 * x.shape[1])


def pool_groups(x):
    """NCHW -> (positions, 4, C): the four pixels of each 2x2 block, in the order fed to the pool unit."""
    n, c, h, w = x.shape
    return x.reshape(n, c, h//2, 2, w//2, 2).transpose(0, 2, 4, 3, 5, 1).reshape(-1, 4, c)


class QuantModel:
    """Symmetric int8: per-channel weights, per-tensor activations. Scales come from training images only."""

    def __init__(self):
        d = np.load(pathlib.Path(__file__).with_name("float_model.npz"))
        self.d = d
        s_in = 1 / 127
        act = self._float_ranges(d["calib"])
        self.layers = []
        for k, (w, b) in enumerate(((d["w1"], d["b1"]), (d["w2"], d["b2"]), (d["w3"], d["b3"]))):
            w = w.reshape(len(w), -1)
            sw = np.abs(w).max(1) / 127
            s_out = act[k] / 127
            m, s = zip(*(fixed_point(float(s_in * q / s_out)) for q in sw))
            self.layers.append(dict(w=np.rint(w / sw[:, None]).astype(np.int64).T,       # (K, filters)
                                    bias=np.rint(b / (s_in * sw)).astype(np.int64),
                                    mult=np.array(m, np.int64), shift=np.array(s, np.int64), relu=k < 2))
            s_in = s_out

    @staticmethod
    def _float_ranges(x, w=None):
        d = np.load(pathlib.Path(__file__).with_name("float_model.npz"))
        out = []
        for w, b in ((d["w1"], d["b1"]), (d["w2"], d["b2"])):
            y = np.maximum(windows(x) @ w.reshape(len(w), -1).T + b, 0)
            n, h = len(x), x.shape[2]
            x = y.reshape(n, h, h, -1).transpose(0, 3, 1, 2)
            out.append(x.max())
            x = pool_groups(x).max(1).reshape(n, h//2, h//2, -1).transpose(0, 3, 1, 2)
        out.append(np.abs(x.reshape(len(x), -1) @ d["w3"].T + d["b3"]).max())
        return out

    def run(self, images, op):
        """Integer inference. `op` receives every tile and pool operation and returns its result, so the same
        schedule can drive the reference model or generate stimulus for the RTL."""
        x = np.rint(images * 127).astype(np.int64)
        n = len(x)
        for L in self.layers[:2]:
            h = x.shape[2]
            y = tiled(windows(x), L, op)
            x = y.reshape(n, h, h, -1).transpose(0, 3, 1, 2)
            c = x.shape[1]
            g = pool_groups(x)
            y = np.concatenate([op("pool", g[:, :, i:i+N]) for i in range(0, c, N)], axis=1)
            x = y.reshape(n, h//2, h//2, c).transpose(0, 3, 1, 2)
        return tiled(x.reshape(n, -1), self.layers[2], op)


def tiled(a, L, op):
    """Splits (rows, K) x (K, cols) into 8 x K x 8 tiles, zero-padding the last ones."""
    rows, cols = a.shape[0], L["w"].shape[1]
    out = np.zeros((rows, cols), np.int64)
    for r in range(0, rows, N):
        ta = np.zeros((N, a.shape[1]), np.int64); part = a[r:r+N]; ta[:len(part)] = part
        for c in range(0, cols, N):
            k = min(N, cols - c)
            tb = np.zeros((a.shape[1], N), np.int64); tb[:, :k] = L["w"][:, c:c+k]
            cfg = [np.concatenate([L[f][c:c+k], np.full(N - k, fill)]) for f, fill in (("bias", 0), ("mult", 1), ("shift", 1))]
            out[r:r+N, c:c+k] = op("mm", ta, tb, *cfg, L["relu"])[:len(part), :k]
    return out


def reference_op(kind, *a):
    return matmul(*a) if kind == "mm" else a[0].max(axis=1)
