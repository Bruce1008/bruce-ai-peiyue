"""混音：音乐垫到人声下面。
避让  1–4 kHz（人声最要紧的频段）固定让 2 dB，说话时再让 4 dB；说话时整体再压 4.5 dB
音量  每段让音乐比人声低 13–18 dB（谱里的“强度”越高离人声越近），最后整体 -14 LUFS、真峰值不超过 -1 dBTP
"""
import numpy as np
from scipy import signal
import fx, media
from fx import SR, amp

BELOW = [18, 17, 16, 14.5, 13]        # 强度 1–5：音乐比人声低多少 dB
BAND, DUCK = (1000, 4000), 4.5


def fit(v, n):
    return np.vstack([v, np.zeros((max(0, n - len(v)), v.shape[1]))])[:n]


def voice(path, dur, clean=False):
    """视频自己的声音，调到 -16 LUFS。默认一点不修；clean：没修过的原始口播，低切、轻压缩、去掉停顿里的底噪"""
    n = int(round(dur * SR))
    v = fit(media.decode(path, SR, 2, af='highpass=f=70,acompressor=threshold=-28dB:ratio=2.5:attack=8:release=180:knee=6' if clean else None), n)
    v *= amp(-16 - fx.lufs(v))
    if clean:
        hop = SR // 100
        m = n // hop
        lv = 10 * np.log10((v[:m * hop].mean(1).reshape(m, hop) ** 2).mean(1) + 1e-12)
        op = (lv > max(-42, np.percentile(lv, 8) + 6)).astype(float)
        op = np.convolve(op, np.ones(31))[8:8 + m] > .5
        v *= fx.smooth(np.r_[np.repeat(op.astype(float), hop), np.full(n - m * hop, float(op[-1]))], 20)[:, None]
    return v


def duck_curve(speech, n, bridge=.42, attack=.14, release=.38):
    """0–1：1 = 完全压下。字与字之间的短停顿不松开，免得一抽一抽"""
    reg = []
    for a, b in speech:
        if reg and a - reg[-1][1] < bridge:
            reg[-1][1] = b
        else:
            reg.append([a, b])
    d = np.zeros(n)
    for a, b in reg:
        i, j = max(0, int((a - attack - .1) * SR)), min(n, int((b + release + .1) * SR))
        t = np.arange(i, j) / SR
        d[i:j] = np.maximum(d[i:j], np.minimum(np.clip((t - (a - attack - .02)) / attack, 0, 1), np.clip(1 - (t - (b + .06)) / release, 0, 1)))
    return .5 - .5 * np.cos(np.pi * d)


def steps(starts, vals, n):
    """每段一个值 -> 平滑的逐采样曲线。变大的在边界前到位；变小的过了边界第一拍再慢慢降，别把重拍也压没了"""
    c = np.full(n, float(vals[0]))
    for s, a, b in zip(starts[1:], vals, vals[1:]):
        c[max(0, int((s + (-.12 if b > a else .45)) * SR)):] = b
    return fx.smooth(c, 240 if len(vals) > 1 else 10)


def band_dip(x, curve_db):
    """在人声频段按曲线（dB，负数）让开；零相位，不改别的频段"""
    b = signal.sosfiltfilt(signal.butter(1, BAND, 'band', fs=SR, output='sos'), x, axis=0)
    return x + b * (amp(curve_db) - 1)[:, None]


def mix(bus, sfx, secs, speech, v, louder=0.0):
    """secs：[{start, end, power 强度}]。-> 各种音轨和每段的音量差"""
    n = len(v)
    bus = fx.glue(fx.hp(bus, 32), -27, 2.2) + fx.hp(sfx, 30)
    k = min(n, int(.6 * SR))
    bus[-k:] *= np.cos(np.linspace(0, np.pi / 2, k))[:, None] ** 2             # 片尾淡出
    d = duck_curve(speech, n)
    flat = band_dip(bus, np.full(n, -2.0))                                    # 不压的版本：只固定让 2 dB
    wet = band_dip(bus, -2.0 - 4.0 * d) * amp(-DUCK * d)[:, None]
    talk = np.zeros(n, bool)
    for a, b in speech:
        talk[max(0, int(a * SR)):int(b * SR)] = True
    kv, kw = (fx.kweight(v) ** 2).sum(1), (fx.kweight(wet) ** 2).sum(1)
    lev = lambda q, i, j, m: -0.691 + 10 * np.log10(q[i:j][m].mean() + 1e-12)
    gain, below = [], []
    for s in secs:
        i, j = int(s['start'] * SR), int(s['end'] * SR)
        m = talk[i:j]
        if m.sum() > .5 * SR:
            goal = float(np.interp(s['power'], range(1, 6), BELOW))
            gain.append(lev(kv, i, j, m) - goal - lev(kw, i, j, m))
        else:                                                                 # 这段没人说话：音乐可以大大方方出来
            goal = 5.0
            gain.append(-16 - goal - lev(kw, i, j, np.ones(j - i, bool)))
        below.append(goal - louder)
    g = amp(steps([s['start'] for s in secs], gain, n) + louder)[:, None]
    return dict(bgm=wet * g, flat=flat * g, voice=v, below=below)
