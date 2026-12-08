"""采样器：真实乐器的录音（全部 CC0）-> 一个个音符。用到哪件乐器就下哪件，下载后按 git 的 SHA-1 校验。
音高、起音点、音量都是事先量好的，存在 samples.json，不信文件名。
    python3 sampler.py            下载常用的乐器
    python3 sampler.py all        全部下载
GitHub 连不上：PEIYUE_MIRROR=https://某个镜像/ python3 sampler.py（内容有校验，用镜像也不怕被换）
"""
import os, sys, re, json, hashlib, subprocess, functools, warnings, urllib.parse
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import home
import numpy as np
from fractions import Fraction
from scipy import signal
from scipy.io import wavfile
import fx
from fx import SR

warnings.filterwarnings('ignore', category=wavfile.WavFileWarning)
_J = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'samples.json'), encoding='utf-8'))
M, ROOT = _J['parts'], f'{home.DATA}/samples'

# kind: decay 敲或拨，自己衰减；sustain 拉弦，要淡入淡出。release 松键后收尾的秒数。
# lead 拉弦起音慢，提前这么多秒开始，听起来才在拍上。split 力度到多少换强音层。
VOICES = {
    'piano':        dict(parts=['piano'], kind='decay', release=.40, split=74, lo=33, hi=90),
    'vibraphone':   dict(parts=['vibraphone'], kind='decay', release=.8, split=127, lo=55, hi=79),
    'marimba':      dict(parts=['marimba'], kind='decay', release=1.5, split=127, lo=48, hi=76),
    'glockenspiel': dict(parts=['glockenspiel'], kind='decay', release=1.5, split=100, lo=79, hi=103),
    'harp':         dict(parts=['harp'], kind='decay', release=.9, split=127, lo=36, hi=96),
    'bass_pizz':    dict(parts=['bass_pizz'], kind='decay', release=.22, split=100, lo=28, hi=50),
    'pizz':         dict(parts=['cello_pizz', 'viola_pizz'], cross=55, kind='decay', release=.5, split=90, lo=36, hi=79),
    'strings':      dict(parts=['cello_sus', 'viola_sus'], cross=55, kind='sustain', release=.55, attack=.18, lead=.17, split=127, lo=36, hi=76),
    'cello':        dict(parts=['cello_sus'], kind='sustain', release=.6, attack=.2, lead=.18, split=127, lo=36, hi=66),
    'spic':         dict(parts=['cello_spic', 'viola_spic'], cross=55, kind='decay', release=.22, split=62, lo=36, hi=79),
    'trem':         dict(parts=['cello_trem', 'viola_trem'], cross=55, kind='sustain', release=.5, attack=.22, lead=.15, split=127, lo=40, hi=76),
    'trem_hi':      dict(parts=['violin_trem'], kind='sustain', release=.5, attack=.22, lead=.15, split=127, lo=55, hi=86),
    'bass_sus':     dict(parts=['bass_sus'], kind='sustain', release=.5, attack=.15, lead=.14, split=127, lo=28, hi=50),
    'vib_bowed':    dict(parts=['vib_bowed'], kind='sustain', release=.35, attack=.06, lead=.05, split=127, lo=55, hi=79),
    'violins':      dict(parts=['violin_sus'], kind='sustain', release=.5, attack=.18, lead=.17, split=127, lo=55, hi=88),
}
# 鼓：名字 -> (音源, 文件名正则（从轻到重）)
DRUMS = {
    'kick':   ('bassdrum', ['hit_v2', 'hit_v3', 'hit_v5']),
    'cajon':  ('cajon', ['hit1_mp', 'hit1_f_']),
    'slap':   ('cajon', ['hit3_p_', 'hit3_mp', 'hit3_f_']),
    'ghost':  ('cajon', ['hit2_pp', 'hit2_mp']),
    'frame':  ('framedrum', ['HDrumL_HitMuted_v2', 'HDrumL_Hit_v2', 'HDrumL_Hit_v3']),
    'clap':   ('clap', ['Clap_rr']),
    'hat':    ('hihat', ['HitC_v1', 'HitC_v2', 'HitC_v3']),
    'wood':   ('woodblock', ['click_pp', 'click_mp', 'click2_mp']),
    'swell':  ('cymbal', ['cresc_1.5s']),
    'swell4': ('cymbal', ['cresc_4s']),
    'cym':    ('cymbal', ['hit_pp1']),
    'boom':   ('bassdrum2', ['hit_mf1', 'hit_f\\.', 'hit_ff']),
    'clave':  ('claves', ['Claves1_Hit_v1', 'Claves1_Hit_v2', 'Claves1_Hit_v3']),
    'clave2': ('claves', ['Claves2_Hit_v1', 'Claves2_Hit_v2', 'Claves2_Hit_v3']),
    'metal':  ('brakedrum', ['Drum1_Hammer_v1', 'Drum1_Hammer_v2', 'Drum1_Hammer_v3']),
    'metal2': ('brakedrum', ['Drum2_Susp_v1', 'Drum2_Susp_v2']),
}
FX_PARTS = {'impact': ['bassdrum2'], 'soft_impact': ['bassdrum2'], 'reverse': ['cymbal'], 'riser': []}
BASE = ['piano', 'bass_pizz', 'cello_pizz', 'viola_pizz', 'cello_spic', 'viola_spic', 'cello_sus', 'marimba'] + sorted({p for p, _ in DRUMS.values()})


# ------------------------------------------------------------------ 下载
def _sha(p):
    b = open(p, 'rb').read()
    return hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest()


def ensure(parts):
    """缺的录音下载下来。已经有的（大小对得上）跳过，断了再跑会接着下"""
    for turn in range(4):
        todo = []
        for n in parts:
            for f in M[n]['files']:
                p = f"{ROOT}/{M[n]['lib']}/{f['path']}"
                if not (os.path.exists(p) and os.path.getsize(p) == f['size']):
                    todo.append((f"https://raw.githubusercontent.com/sgossner/{M[n]['lib']}/{_J['commit'][M[n]['lib']]}/" + urllib.parse.quote(f['path']), p, f))
        if not todo:
            return
        print(f"下载乐器录音：{len(todo)} 个文件，{sum(f['size'] for *_, f in todo) / 1e6:.0f} MB", flush=True)
        cfg = ''.join(f'url = "{os.environ.get("PEIYUE_MIRROR", "")}{u}"\noutput = "{p}"\n' for u, p, _ in todo)
        subprocess.run(['curl', '-sS', '-f', '-L', '--retry', '4', '--create-dirs', '--http1.1', '-Z', '--parallel-immediate', '--parallel-max', '16', '-K', '-'], input=cfg.encode())
        for _, p, f in todo:
            if os.path.exists(p) and (os.path.getsize(p) != f['size'] or _sha(p) != f['sha']):
                os.remove(p)
    raise SystemExit(f'还差 {len(todo)} 个乐器录音没下完：多半是连不上 GitHub。再跑一次会接着下；一直不行，用代理，或设 PEIYUE_MIRROR')


def parts_of(tracks):
    """这份谱要用哪些录音"""
    need = set()
    for t in tracks:
        inst, names = t['opt']['乐器'], {x[2] for x in t['notes']}
        if inst == 'drums':
            need |= {DRUMS[x][0] for x in names if x in DRUMS}
        elif inst == 'fx':
            need |= {p for x in names for p in FX_PARTS[x]}
        elif inst in VOICES:
            need |= set(VOICES[inst]['parts'])
    return sorted(need)


# ------------------------------------------------------------------ 弹
@functools.lru_cache(None)
def rows(part):
    return [dict(f, file=f"{M[part]['lib']}/{f['path']}") for f in M[part]['files']]


@functools.lru_cache(160)
def load(rel):
    sr, x = wavfile.read(f'{ROOT}/{rel}')
    x = (x / float(2 ** (8 * x.dtype.itemsize - 1))).astype(np.float32) if x.dtype.kind == 'i' else x.astype(np.float32)
    if x.ndim == 1:
        x = np.column_stack([x, x])
    return sr, x[:, :2] - x[:, :2].mean(0)


@functools.lru_cache(700)
def _tone(rel, on, sr, semi, need):
    """从起音点开始取 need 秒，变调 semi 个半音"""
    _, x = load(rel)
    step = sr / SR * 2 ** (semi / 12)
    x = x[on:on + int((need + .1) * SR * step) + 64].astype(np.float64)
    f = Fraction(step).limit_denominator(480)
    return signal.resample_poly(x, f.denominator, f.numerator, axis=0)


RR = [0]      # 同一个音有几条录音，轮着用。每段从头轮（play 里清零），改一段不会带着别的段落变


def note(voice, p, vel, dur):
    """-> (声音, 提前多少采样开始)"""
    V = VOICES[voice]
    R = rows(V['parts'][0] if len(V['parts']) == 1 or p < V['cross'] else V['parts'][1])
    Ls = sorted({r['layer'] for r in R})
    L = Ls[-1] if vel >= V['split'] else Ls[0]
    near = sorted((abs(r['midi'] - p), r['file']) for r in R if r['layer'] == L)
    best = [f for d, f in near if d == near[0][0]]
    RR[0] += 1
    r = next(r for r in R if r['file'] == best[RR[0] % len(best)])
    rel = V['release']
    need = dur + rel * 1.6 + V.get('lead', 0)
    y = _tone(r['file'], r['onset'], r['sr'], round(p - r['midi'] - r['cents'] / 100, 2), float(np.ceil(need * 2) / 2)).copy()
    n = int(need * SR)
    if V['kind'] == 'sustain' and len(y) < n:            # 录音不够长：交叉淡化接着拉
        xf, a = int(.5 * SR), int(.6 * SR)
        loop = y[a:int(len(y) * .85)]
        y = y[:int(len(y) * .85)]
        while len(y) < n and len(loop) > 2 * xf:
            w = np.sqrt(np.linspace(0, 1, xf))[:, None]
            y = np.vstack([y[:-xf], y[-xf:] * w[::-1] + loop[:xf] * w, loop[xf:]])
    y = y[:n]
    t = np.arange(len(y)) / SR
    env = np.ones(len(y))
    k = min(len(y), int(V.get('attack', .0012) * SR))
    env[:k] *= np.sin(np.linspace(0, np.pi / 2, k)) ** (2 if V['kind'] == 'sustain' else 1)
    off = dur + V.get('lead', 0)
    env *= np.where(t > off, np.exp(-6.91 * (t - off) / (rel * 1.6)), 1)
    k = min(len(y), int(.02 * SR))
    env[-k:] *= np.linspace(1, 0, k)
    v = vel / 127
    y = y * env[:, None] * fx.amp(r['gain']) * v ** 1.6
    if V['kind'] == 'decay' and v < .8:                  # 弹得轻，音色也暗一点
        y = fx.lp(y, 4500 + 11000 * v, 1)
    return y, int(V.get('lead', 0) * SR)


@functools.lru_cache(64)
def _drum_rows(name):
    part, pats = DRUMS[name]
    return [g for g in ([r for r in rows(part) if re.search(p, os.path.basename(r['path']))] for p in pats) if g]


def drum(name, vel, rng):
    """-> (声音, 提前多少采样开始)。渐强镲片的峰值对齐到音符位置"""
    lay = _drum_rows(name)
    g = lay[min(len(lay) - 1, int(vel / 128 * len(lay)))]
    r = g[int(rng.integers(len(g)))]
    swell = name.startswith('swell')
    semi = 0 if swell else round(float(rng.uniform(-.25, .25)), 1)
    y = _tone(r['file'], r['onset'], r['sr'], semi, min(6.0, float(np.ceil(r['len'] / r['sr'] * 2) / 2))).copy()
    y *= fx.amp(-12 - r['peak']) * (vel / 127) ** 1.4
    lead = 0
    if swell:
        e = np.convolve((y ** 2).mean(1), np.ones(2400) / 2400, 'same')
        lead = int(np.argmax(e))
        y[lead:] *= np.exp(-np.arange(len(y) - lead) / SR / .35)[:, None]
    k = min(len(y), int(.01 * SR))
    y[-k:] *= np.linspace(1, 0, k)[:, None]
    return y, lead


def put(out, y, at):
    """把一段声音叠到 out 的第 at 个采样上，两头超出的剪掉"""
    a = max(0, -at)
    at = max(0, at)
    y = y[a:a + max(0, len(out) - at)]
    out[at:at + len(y)] += y


if __name__ == '__main__':
    ensure(list(M) if sys.argv[1:] == ['all'] else BASE)
    print('乐器录音就绪')
