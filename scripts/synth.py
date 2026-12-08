"""合成的音色：铺底、电子低音、音序、电子底鼓、音效。只当配角，主音色一律用真实乐器的录音。"""
import numpy as np
import fx
from fx import SR

NAMES = {'warm_pad': dict(cut=750, air=0.0), 'dark_pad': dict(cut=420, air=0.0), 'airy_pad': dict(cut=1100, air=.012)}


def pad(name, notes, n, rng):
    P = NAMES[name]
    out = np.zeros((n, 2))
    for t0, d, p, v in notes:
        at, rel = min(.9, d * .4), 1.3
        m = int((d + rel) * SR)
        t = np.arange(m) / SR
        env = np.sin(np.clip(t / at, 0, 1) * np.pi / 2) ** 2 * np.where(t > d, np.exp(-5 * (t - d) / rel), 1)
        f = 440 * 2 ** ((p - 69) / 12)
        lfo = 1 + .25 * np.sin(2 * np.pi * rng.uniform(.07, .13) * t + rng.uniform(0, 6.28))
        y = np.zeros((m, 2))
        for cents, pan in ((-7, -.7), (0, 0), (6, .7)):
            fc = f * 2 ** (cents / 1200)
            s = np.zeros(m)
            for h in range(1, 40):
                if fc * h > 3200:
                    break
                g = 1 / h / np.sqrt(1 + (fc * h / P['cut']) ** 4)
                if g < 1e-3:
                    break
                s += g * (lfo ** (h - 1 > 1)) * np.sin(2 * np.pi * fc * h * t + rng.uniform(0, 6.28))
            a = (pan + 1) * np.pi / 4
            y += np.column_stack([s * np.cos(a), s * np.sin(a)])
        y *= (env * (v / 127) ** 1.3 * .06)[:, None]
        i = int(t0 * SR)
        if i < 0:
            y, i = y[-i:], 0
        y = y[:max(0, n - i)]
        out[i:i + len(y)] += y
    out = fx.chorus(out)
    return fx.hp(out, 110)


def bass(notes, n, rng):
    out = np.zeros((n, 2))
    for t0, d, p, v in notes:
        m = int((d + .25) * SR)
        t = np.arange(m) / SR
        f = 440 * 2 ** ((p - 69) / 12)
        env = np.clip(t / .009, 0, 1) * (.55 + .45 * np.exp(-t / .28)) * np.where(t > d, np.exp(-(t - d) / .05), 1)
        s = np.sin(2 * np.pi * f * t) + .42 * np.sin(4 * np.pi * f * t) * np.exp(-t / .5) + .16 * np.sin(6 * np.pi * f * t) * np.exp(-t / .22)
        s = np.tanh(1.3 * s) * env * (v / 127) ** 1.4 * .25
        i = max(0, int(t0 * SR))
        s = s[:max(0, n - i)]
        out[i:i + len(s)] += s[:, None]
    return fx.lp(out, 520)


# ---------------------------------------------------------------- 科技悬疑用的电子配角：音序、脉冲低音、低频嗡鸣、上升和冲击
NAMES['drone'] = dict(cut=260, air=.0)
FX = ('impact', 'soft_impact', 'riser', 'reverse')


def _reso(f, fc, q):
    """二阶共振低通的幅度"""
    r = f / fc
    return 1 / np.sqrt((1 - r ** 2) ** 2 + (r / q) ** 2)


def seq(notes, n, rng):
    """音序：锯齿波过共振低通，每个音头亮一下马上暗下去。力度越大滤波开得越多，所以整段可以慢慢变亮。"""
    out = np.zeros((n, 2))
    for k, (t0, d, p, v) in enumerate(sorted(notes)):
        m = int((d + .10) * SR)
        t = np.arange(m) / SR
        f = 440 * 2 ** ((p - 69) / 12)
        fc = (340 + 1300 * (v / 127) ** 1.6) * (1 + 1.6 * np.exp(-t / .045))
        env = np.clip(t / .003, 0, 1) * np.exp(-t / (.16 + d * .4)) * np.where(t > d, np.exp(-(t - d) / .03), 1)
        y = np.zeros((m, 2))
        for cents, pan in ((-6, -.55), (5, .55)):
            ff = f * 2 ** (cents / 1200)
            s = np.zeros(m)
            for h in range(1, 48):
                if ff * h > 6500:
                    break
                s += (1 / h) * np.minimum(_reso(ff * h, fc, 2.0), 2.2) * np.sin(2 * np.pi * ff * h * t + .7 * h)
            a = (pan + 1) * np.pi / 4
            y += np.column_stack([s * np.cos(a), s * np.sin(a)])
        y = np.tanh(.8 * y) * (env * (v / 127) ** 1.2 * .16)[:, None]
        i = max(0, int(t0 * SR))
        y = y[:max(0, n - i)]
        out[i:i + len(y)] += y
    return fx.lp(fx.hp(out, 90), 4200, 1)


def pulse_bass(notes, n, rng):
    """脉冲低音：低八度正弦垫底 + 闷的锯齿波，手机喇叭靠 120–400 Hz 的泛音听见它"""
    out = np.zeros((n, 2))
    for t0, d, p, v in notes:
        m = int((d + .12) * SR)
        t = np.arange(m) / SR
        f = 440 * 2 ** ((p - 69) / 12)
        fc = (150 + 330 * (v / 127) ** 1.5) * (1 + 1.3 * np.exp(-t / .05))
        env = np.clip(t / .004, 0, 1) * (.45 + .55 * np.exp(-t / .12)) * np.where(t > d, np.exp(-(t - d) / .025), 1)
        s = np.sin(2 * np.pi * f * t) * .9
        for h in range(1, 24):
            if f * h > 1600:
                break
            s += (.9 / h) * np.minimum(_reso(f * h, fc, 1.4), 1.8) * np.sin(2 * np.pi * f * h * t)
        s = np.tanh(1.1 * s) * env * (v / 127) ** 1.3 * .3
        i = max(0, int(t0 * SR))
        s = s[:max(0, n - i)]
        out[i:i + len(s)] += s[:, None]
    return fx.lp(fx.hp(out, 28), 900)


def effects(notes, n, rng):
    """冲击、上升、倒放镲。冲击和镲从真实录音来，只有低频下坠和上升的风声是合成的。"""
    import sampler
    out = np.zeros((n, 2))
    put = lambda y, t: sampler.put(out, y, int(round(t * SR)))
    for t0, d, p, v in notes:
        k, g = p, (v / 127) ** 1.2
        if k in ('impact', 'soft_impact'):
            y, _ = sampler.drum('boom', 127 if k == 'impact' else 80, rng)
            put(y * g * (1.0 if k == 'impact' else .55), t0)
            m = int(1.4 * SR)
            t = np.arange(m) / SR
            f = 46 + 40 * np.exp(-t / .09)
            s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.clip(t / .004, 0, 1) * np.exp(-t / (.38 if k == 'impact' else .2)) * .20
            put(np.column_stack([s, s]) * g * (1.0 if k == 'impact' else .6), t0)
        elif k == 'riser':
            m = int(d * SR)
            t = np.arange(m) / m
            z = rng.standard_normal((m, 2))
            y = np.zeros((m, 2))
            edges = np.geomspace(350, 7000, 9)
            for j, (lo, hi) in enumerate(zip(edges, edges[1:])):       # 中心频率往上走的噪声
                y += fx.lp(fx.hp(z, lo), hi) * np.exp(-((t * 8 - j - .5) / 1.3) ** 2)[:, None]
            y *= (t ** 2.2 * np.clip((1 - t) / .02, 0, 1) * .02)[:, None]
            put(y * g, t0)
        elif k == 'reverse':
            y, lead = sampler.drum('cym', 110, rng)
            m = min(len(y), int(d * SR))
            y = y[:m][::-1] * (np.linspace(0, 1, m) ** 1.5 * np.clip((m - np.arange(m)) / (.012 * SR), 0, 1))[:, None]
            put(y * g * .45, t0)
    return out


def ekick(hits, n):
    """电子底鼓：很短的下坠正弦，科技段垫在真鼓下面"""
    out = np.zeros((n, 2))
    m = int(.32 * SR)
    t = np.arange(m) / SR
    f = 47 + 95 * np.exp(-t / .022)
    y = np.tanh(1.6 * np.sin(2 * np.pi * np.cumsum(f) / SR)) * np.clip(t / .0015, 0, 1) * np.exp(-t / .11) * np.clip((m - np.arange(m)) / (.02 * SR), 0, 1)
    for s, v in hits:
        i = max(0, int(round(s * SR)))
        q = min(m, n - i)
        if q > 0:
            out[i:i + q] += (y[:q] * .25 * (v / 127) ** 1.3)[:, None]
    return out
