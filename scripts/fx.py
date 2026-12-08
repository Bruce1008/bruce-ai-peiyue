"""效果和计量：滤波、混响、合唱、压缩、真峰值限幅、响度。全部是 48 kHz 立体声 float64，形状 (n, 2)。"""
import numpy as np
from scipy import signal
from scipy.ndimage import minimum_filter1d
import pyloudnorm as pyln

SR = 48000
db = lambda x: 20 * np.log10(np.maximum(np.abs(x), 1e-12))
amp = lambda d: 10 ** (d / 20)


def lufs(x):
    if len(x) < int(.4 * SR) + 1:
        x = np.vstack([x, np.zeros((int(.4 * SR) + 1 - len(x), x.shape[1]))])
    return pyln.Meter(SR).integrated_loudness(x)


def kweight(x):
    for f in pyln.Meter(SR)._filters.values():
        x = signal.lfilter(f.b, f.a, x, axis=0)
    return x


def level_in(x, mask):
    """只看 mask 为真的地方，K 加权平均响度（和 LUFS 同一刻度）"""
    k = kweight(x)[mask]
    return -0.691 + 10 * np.log10((k ** 2).mean(0).sum() + 1e-12)


def hp(x, f, order=2):
    return signal.sosfilt(signal.butter(order, f, 'high', fs=SR, output='sos'), x, axis=0)


def lp(x, f, order=2):
    return signal.sosfilt(signal.butter(order, f, 'low', fs=SR, output='sos'), x, axis=0)


def peaking(x, f, gain, q=.8):
    a, w = 10 ** (gain / 40), 2 * np.pi * f / SR
    al = np.sin(w) / (2 * q)
    b = np.array([1 + al * a, -2 * np.cos(w), 1 - al * a])
    c = np.array([1 + al / a, -2 * np.cos(w), 1 - al / a])
    return signal.lfilter(b / c[0], c / c[0], x, axis=0)


def room_ir(rt=1.6, pre=.018, seed=7, dark=1.0):
    """合成的房间脉冲响应：早期反射 + 分频衰减的尾巴（低频长、高频短），左右不相关"""
    r = np.random.default_rng(seed)
    n = int(SR * (rt * 1.15 + pre))
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    for lo, hi, k, g in ((60, 250, 1.05, .9), (250, 1200, 1.0, 1.0), (1200, 4000, .72, .62 / dark), (4000, 11000, .4, .3 / dark)):
        z = signal.sosfilt(signal.butter(2, (lo, hi), 'band', fs=SR, output='sos'), r.standard_normal((n, 2)), axis=0)
        z /= np.sqrt((z ** 2).mean())
        out += g * z * np.exp(-6.91 * t / (rt * k))[:, None]
    out *= (1 - np.exp(-t / .012))[:, None]
    p = int(pre * SR)
    out = np.vstack([np.zeros((p, 2)), out[:-p]])
    for _ in range(9):
        i = int(SR * r.uniform(.006, .05))
        out[i] += r.uniform(.4, 1, 2) * r.choice([-1, 1]) * out.std() * 14 * np.exp(-i / SR / .03)
    return out / np.sqrt((out ** 2).sum(0)).mean()


def reverb(x, ir, wet_db):
    """返回 干 + 湿；湿声相对干声的能量由 wet_db 决定"""
    w = np.column_stack([signal.oaconvolve(x[:, c], ir[:, c])[:len(x)] for c in (0, 1)])
    w = hp(w, 160)
    return x + w * amp(wet_db)


def chorus(x, depth_ms=3.0, rate=.35, base_ms=14, mix=.45):
    n = len(x)
    t = np.arange(n)
    y = np.empty_like(x)
    for c in (0, 1):
        d = (base_ms + depth_ms * np.sin(2 * np.pi * rate * t / SR + c * np.pi / 2)) * SR / 1000
        y[:, c] = np.interp(t - d, t, x[:, c], left=0)
    return x * (1 - mix / 2) + y * mix


def pingpong(x, sec, feedback=.42, wet_db=-9, cut=(350, 3200), taps=6):
    """左右来回的回声：每次更暗、更轻"""
    d = int(sec * SR)
    out = x.copy()
    y = lp(hp(x, cut[0]), cut[1], 1).mean(1)
    for k in range(1, taps + 1):
        if d * k >= len(x):
            break
        g = amp(wet_db) * feedback ** (k - 1)
        a = (.25 if k % 2 else .75) * np.pi / 2
        out[d * k:, 0] += y[:-d * k] * g * np.cos(a)
        out[d * k:, 1] += y[:-d * k] * g * np.sin(a)
        y = lp(y[:, None], cut[1] * .9, 1)[:, 0]
    return out


def momentary_max(x):
    """最响的 400 毫秒（K 加权）"""
    k = (kweight(x) ** 2).sum(1)
    w = int(.4 * SR)
    c = np.r_[0, np.cumsum(k)]
    return -0.691 + 10 * np.log10(max(1e-12, ((c[w:] - c[:-w]) / w).max()))


def smooth(g, ms):
    k = max(1, int(ms * SR / 1000))
    w = np.hanning(k + 2)[1:-1]
    return signal.oaconvolve(np.r_[np.full(k, g[0]), g, np.full(k, g[-1])], w / w.sum(), 'same')[k:-k]


def glue(x, thr=-22, ratio=1.8, attack=25, release=220):
    """轻压缩，把几层乐器粘在一起"""
    hop = 48
    n = len(x) // hop + 1
    p = np.pad((x ** 2).mean(1), (0, n * hop - len(x))).reshape(n, hop).mean(1)
    lv = 10 * np.log10(p + 1e-12)
    over = np.maximum(0, lv - thr) * (1 - 1 / ratio)
    g, s = np.empty(n), 0.0
    ka, kr = np.exp(-1 / attack), np.exp(-1 / release)
    for i, o in enumerate(over):
        k = ka if o > s else kr
        s = k * s + (1 - k) * o
        g[i] = s
    return x * amp(-np.interp(np.arange(len(x)), np.arange(n) * hop, g))[:, None]


def peaks(x):
    """每个采样附近的真峰值。分块算，长视频不吃内存"""
    out, c, o = np.empty(len(x)), 30 * SR, 256
    for i in range(0, len(x), c):
        a, b, m = max(0, i - o), min(len(x), i + c + o), min(c, len(x) - i)
        up = np.abs(signal.resample_poly(x[a:b], 4, 1, axis=0)).max(1)[:(b - a) * 4].reshape(-1, 4).max(1)
        out[i:i + m] = up[i - a:i - a + m]
    return out


def true_peak_db(x):
    return float(db(max(peaks(x).max(), np.abs(x).max())))


def limit(x, ceil_db):
    """预读真峰值限幅"""
    need = np.minimum(1, amp(ceil_db) / np.maximum(peaks(x), 1e-9))
    hold = minimum_filter1d(need, 2 * int(.004 * SR) + 1)
    rel = int(.06 * SR)
    m = minimum_filter1d(hold, rel, origin=-(rel // 2) + 1) * .35 + hold * .65      # 慢一点松开，少一点抽动
    return x * np.minimum(np.minimum(smooth(m, 6), 1), hold)[:, None]


def to_lufs(x, target, ceil_db, rounds=6):
    """调到目标响度，同时真峰值不超过 ceil_db"""
    y = x * amp(target - lufs(x))
    for _ in range(rounds):
        z = limit(y, ceil_db)
        e = target - lufs(z)
        if abs(e) < .03:
            break
        y = y * amp(e)
    return z
