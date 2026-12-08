"""用户自带音乐：不作曲，只剪切、对齐段落（压低和避让在 mix.py）。
找出音乐的拍子和小节线；每到一个段落边界，就跳到最合适的一条小节线上接着放，让重拍正好落在边界。
强度高的段落优先接到音乐里更响的部分；放到头了就跳回前面。接缝用 90 毫秒交叉淡化，落在重拍上。
"""
import numpy as np
from scipy import signal
import fx, media
from fx import SR


def beats(x):
    """-> (bpm, 小节线秒数列表)"""
    h, w = 512, 2048
    m = x.mean(1)
    _, _, Z = signal.stft(m, SR, nperseg=w, noverlap=w - h)
    S = np.log1p(200 * np.abs(Z))
    fl = np.maximum(0, np.diff(S, axis=1)).sum(0)
    fl = fl - signal.medfilt(fl, 31)
    fl = np.maximum(0, fl) / (fl.std() + 1e-9)
    low = np.maximum(0, np.diff(S[1:8], axis=1)).sum(0)
    fr = SR / h
    n = 1 << int(np.ceil(np.log2(2 * len(fl))))
    ac = np.fft.irfft(np.abs(np.fft.rfft(fl, n)) ** 2)[:len(fl)]
    best = (0, 100.0)
    for bpm in np.arange(66, 150, .05):
        p = 60 / bpm * fr
        idx = p * np.arange(1, 17)
        idx = idx[idx < len(ac) - 1]
        sc = np.interp(idx, np.arange(len(ac)), ac).mean() * np.exp(-.5 * (np.log2(bpm / 108) / .9) ** 2)
        best = max(best, (sc, bpm))
    bpm = float(best[1])
    p = 60 / bpm * fr
    comb = lambda env, off, per: np.interp(np.arange(off, len(env) - 1, per), np.arange(len(env)), env).mean()
    # 拍点要看低频（底鼓、贝斯）：只看全频段，容易落到踩镲的反拍上
    low = low / (low.std() + 1e-9)
    off = max(np.arange(0, p, .25), key=lambda o: comb(low, o, p) + .35 * comb(fl, o, p))
    bar = max(range(4), key=lambda k: comb(low, off + k * p, 4 * p))
    t = np.arange(off + bar * p, len(fl), 4 * p) / fr
    return bpm, t


def arrange(path, segs, end, use=None, bpm=None, downbeat=None):
    """segs：[{start, power}]，power 0 是不放。use=(起, 止)：只用音乐里的这一段（有刺耳的、不想用的部分就避开）"""
    x = media.decode(path, SR, 2)
    if use:
        x = x[int(use[0] * SR):int(use[1] * SR)]
    if bpm and downbeat is not None:                                   # 用户知道速度和第一拍在哪，就不猜
        bars = np.arange(downbeat - (use[0] if use else 0), len(x) / SR, 240 / bpm)
        bars = bars[bars >= 0]
    else:
        bpm, bars = beats(x)
    dur = len(x) / SR
    hop = int(.5 * SR)
    rms = np.array([fx.db(np.sqrt((x[i:i + hop] ** 2).mean())) for i in range(0, len(x) - hop, hop)])
    live = rms > np.percentile(rms, 90) - 30
    loud = lambda q: float(np.mean(rms[int(q * 2):int(q * 2) + 16])) if int(q * 2) < len(rms) else -99
    rank = lambda q: float((rms[live] < loud(q)).mean()) if live.any() else .5
    n, xf = int(end * SR), int(.09 * SR)
    out = np.zeros((n, 2))
    pos, splices = None, []

    def lay(t, q, t1):
        """从音乐的 q 秒开始，铺到时间线 t–t1"""
        a, k = int(q * SR) - xf, int(t * SR) - xf
        m = int((t1 - t) * SR) + 2 * xf
        s = max(0, -k, -a)
        y = x[a + s:a + m].copy()
        fin = min(xf, len(y))
        if t > 0:
            y[:fin] *= np.sin(np.linspace(0, np.pi / 2, fin))[:, None]
        y[-fin:] *= np.cos(np.linspace(0, np.pi / 2, fin))[:, None]
        k += s
        y = y[:n - k]
        out[k:k + len(y)] += y

    for i, g in enumerate(segs):
        t, t1 = g['start'] if i else 0.0, segs[i + 1]['start'] if i + 1 < len(segs) else end
        if g['power'] <= 0:                                            # 这段不放：前面 0.8 秒淡完
            k, w = int(t * SR) + xf, min(int(t * SR) + xf, int(.8 * SR))
            y = out[k - w:k]
            y *= np.cos(np.linspace(0, np.pi / 2, len(y)))[:, None]
            pos = None
            continue
        while t < t1 - .05:
            need = t1 - t
            c = [(abs(rank(q) - (g['power'] - 1) / 4) * 1.5 + (0 if pos is not None and 0 <= q - pos < 240 / bpm + .01 else .6)
                  + (2 if dur - q < min(need, 12) else 0), q) for q in bars if loud(q) > -60 and q < dur - 4]
            if not c:
                raise SystemExit('音乐太短或太轻，接不起来：换一首，或放宽 --use')
            q = min(c)[1]
            run = min(need, dur - q - .5)
            if run < need:                                             # 放不完：在小节线上收住再跳
                run = max(240 / bpm, np.floor(run / (240 / bpm)) * 240 / bpm)
            lay(t, q, t + run)
            splices.append([round(t, 3), round(float(q), 3)])
            t, pos = t + run, q + run
    return out * fx.amp(-22 - fx.lufs(out)), bpm, splices
