"""照谱演奏：agent 写的配乐谱 -> 声音。一个音都不改，也不替 agent 做任何作曲决定。谱的写法见 references/谱的写法.md"""
import re, glob, os
import numpy as np
import fx, sampler, synth
from fx import SR, amp

DYN = dict(ppp=24, pp=34, p=46, mp=58, mf=70, f=86, ff=102, fff=116)
NOTE = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
SYN = {'synth_bass': synth.bass, 'pulse_bass': synth.pulse_bass, 'seq': synth.seq}
PRE, TAIL = 2.0, 1.5                # 每段前面留 2 秒放弱起，后面留 1.5 秒放余音
# 音色修整：低切、高切、(频率, 增减, Q)
TONE = {
    'piano': (85, 12000, [(280, -1.5, .9), (5500, 3, .6)]), 'vibraphone': (170, 11000, []), 'marimba': (110, 12000, [(5000, 2, .6)]), 'glockenspiel': (500, 9000, [(3200, -3, .8)]),
    'harp': (95, 13000, [(250, -1, .9), (5500, 3, .6)]), 'pizz': (95, 12000, [(320, -1, .9), (5500, 3, .6)]), 'strings': (130, 7500, [(300, -2, .8), (2500, -2, .8)]), 'cello': (90, 4500, [(250, -2, .8)]),
    'violins': (200, 6000, [(2800, -2, .8)]), 'bass_pizz': (38, 3000, [(110, 1.5, .8)]), 'synth_bass': (35, 600, []), 'drums': (40, 12000, [(3500, -2, .7)]),
    'spic': (80, 11000, [(300, -1.5, .9), (4500, 3, .6)]), 'trem': (150, 7000, [(350, -1.5, .8)]), 'trem_hi': (220, 8000, [(2800, -2, .8)]),
    'bass_sus': (35, 1800, []), 'vib_bowed': (180, 9000, []), 'pulse_bass': (30, 1100, []), 'seq': (110, 6000, []), 'fx': (28, 12000, []), 'drone': (38, 1800, []),
    'warm_pad': (110, 3500, []), 'dark_pad': (90, 2500, []), 'airy_pad': (150, 6000, []),
}
OPTS = {'乐器', '音量', '左右', '混响', '回声', '踏板', '低切', '高切', '宽', '松'}
HEAD = ('速度', '第一拍', '混响', '从', '到', '强度', '收')


# ------------------------------------------------------------------ 读谱
def pitch(s):
    m = re.fullmatch(r'([A-G])([#b]?)(-?\d)', s)
    if not m:
        raise ValueError(f'认不出这个音：{s}')
    return NOTE[m[1]] + {'#': 1, 'b': -1, '': 0}[m[2]] + 12 * (int(m[3]) + 1)


def dyn(s):
    if s not in DYN:
        raise ValueError(f'认不出力度 {s}，只有 {" ".join(DYN)}')
    return DYN[s]


def parse(path):
    """-> (这段的设置, [声部])"""
    S, T, cur = dict(速度=120.0, 第一拍=None, 混响=1.8, 强度=3.0, 收=0.0, 文件=os.path.basename(path)), [], None
    for ln, raw in enumerate(open(path, encoding='utf-8'), 1):
        s = raw.split('//')[0].strip()
        if not s:
            continue
        try:
            if s[0] == '[':
                name, rest = re.match(r'\[(.+?)\]\s*(.*)', s).groups()
                cur = dict(name=name, opt=dict(x.split('=') for x in rest.split()), notes=[])
                inst = cur['opt'].get('乐器')
                if inst not in sampler.VOICES and inst not in SYN and inst not in synth.NAMES and inst not in ('drums', 'fx'):
                    raise ValueError(f'没有这件乐器：{inst}')
                if set(cur['opt']) - OPTS:
                    raise ValueError(f'认不出：{"、".join(set(cur["opt"]) - OPTS)}')
                if any(t['name'] == name for t in T):
                    raise ValueError('有两个声部同名')
                T.append(cur)
            elif cur is None:
                k, v = s.split(None, 1)
                S[k] = float(v) if k in HEAD else v
            else:
                line(cur, s)
        except (ValueError, IndexError, AttributeError, KeyError, TypeError) as e:
            raise SystemExit(f'{path} 第 {ln} 行看不懂：{raw.strip()}\n  {e}')
    if not T:
        raise SystemExit(f'{path} 里没有声部')
    return S, T


def line(cur, s):
    """把一行变成音符：(拍, 时值拍, 音高或名字, 力度, 记号)。拍从第 1 小节第 1 拍 = 0 算"""
    bars, what, body = s.split(None, 2)
    m = re.fullmatch(r'(\d+)(?:-(\d+))?', bars)
    if not m:
        raise ValueError(f'小节号写错了：{bars}')
    a, b = int(m[1]), int(m[2] or m[1])
    inst = cur['opt']['乐器']
    for bar in range(a, b + 1):
        at = (bar - 1) * 4
        if inst == 'drums':
            if what not in sampler.DRUMS and what != 'ekick':
                raise ValueError(f'没有这个鼓：{what}，能用 {" ".join(sampler.DRUMS)} ekick')
            grid = re.sub(r'[|\s]', '', body)
            if len(grid) > 16 or set(grid) - set('Xxo.'):
                raise ValueError(f'鼓一小节最多 16 格，只能写 X x o .（这里 {len(grid)} 格）')
            off = 16 - len(grid) if bar == 0 else 0
            cur['notes'] += [(at + (off + i) / 4, .2, what, dict(X=112, x=84, o=54)[c], '') for i, c in enumerate(grid) if c != '.']
        elif inst == 'fx':
            x = re.fullmatch(r'@([\d.]+)(?:-([\d.]+))?(?:\s+(\w+))?', body)
            if what not in synth.FX or not x or (what in ('riser', 'reverse') and not x[2]):
                raise ValueError('音效写成：5 impact @1，或 5 riser @1-5（riser、reverse 要写起止拍）')
            p0 = float(x[1]) - 1
            cur['notes'].append((at + p0, float(x[2]) - 1 - p0 if x[2] else 1, what, dyn(x[3]) if x[3] else 105, ''))
        else:
            d = what.split('>')
            v0, v1 = dyn(d[0]), dyn(d[-1])
            if len(d) == 2 and b > a:                                      # 跨几小节的渐强，均匀分到每小节
                k = b - a + 1
                v0, v1 = v0 + (v1 - v0) * (bar - a) / k, v0 + (v1 - v0) * (bar - a + 1) / k
            toks = []
            for t in body.replace('|', ' ').split():
                toks.append(re.fullmatch(r'(.+?)/([\d.]+)([\^,<>~]*)', t))
                if not toks[-1]:
                    raise ValueError(f'认不出 {t}，要写成 音/格数，比如 D3+A3/8')
            tot = sum(float(t[2]) for t in toks)
            if tot > 16.001:
                raise ValueError(f'一小节 {tot:g} 格，超了 16')
            i = 16 - tot if bar == 0 else 0.0
            i0 = i
            for t in toks:
                n = float(t[2])
                if t[1] != '-':
                    v = v0 + (v1 - v0) * (i - i0) / max(tot, 1) + 16 * t[3].count('^') - 14 * t[3].count(',')
                    for q in t[1].split('+'):
                        p = pitch(q)
                        V = sampler.VOICES.get(inst)
                        if V and not V['lo'] <= p <= V['hi']:
                            raise ValueError(f'{inst} 弹不到 {q}，能弹 {name_of(V["lo"])} 到 {name_of(V["hi"])}')
                        cur['notes'].append((at + i / 4, n / 4, p, float(np.clip(v, 12, 122)), t[3]))
                i += n


def name_of(p):
    return ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'][p % 12] + str(p // 12 - 1)


def load(folder, dur):
    """读一整个文件夹的谱，按“从”排好；没写“到”的，接到下一段开头"""
    P = [parse(f) for f in sorted(glob.glob(f'{folder}/*.txt')) if not os.path.basename(f).startswith('.')]
    if not P:
        raise SystemExit(f'{folder} 里没有谱（.txt）')
    P.sort(key=lambda x: x[0].get('从', 0))
    for i, (S, T) in enumerate(P):
        S.setdefault('从', 0.0)
        S['到'] = min(dur, S.get('到', P[i + 1][0]['从'] if i + 1 < len(P) else dur))
        if S['第一拍'] is None:
            S['第一拍'] = S['从']
        if S['到'] - S['从'] < 1 or not -4 < S['第一拍'] - S['从'] < 8:
            raise SystemExit(f"{S['文件']}：从 {S['从']}、到 {S['到']}、第一拍 {S['第一拍']} 对不上（都是整条视频里的秒数）")
    return P


# ------------------------------------------------------------------ 演奏
def play(S, T, seed=1):
    """-> {声部名: 声音}，长 PRE + 这段 + TAIL。每个声部按“音量”对齐到同一把尺子上"""
    a, end = S['从'], S['到'] - S['从']
    n, beat, first = int(round((PRE + end + TAIL) * SR)), 60 / S['速度'], S['第一拍'] - a
    body = slice(int(PRE * SR), int((PRE + end) * SR))
    sampler.ensure(sampler.parts_of(T))
    sampler.RR[0] = 0
    out = {}
    for k, t in enumerate(T):
        o, rng = t['opt'], np.random.default_rng(seed * 101 + k)
        inst, ped, hum = o['乐器'], float(o.get('踏板', 0)), float(o.get('松', 6)) / 1000
        ev, chord = [], {}
        for b, d, p, v, mk in sorted(t['notes'], key=lambda x: (x[0], x[2] if isinstance(x[2], int) else 0)):
            s = first + b * beat
            if s > end - .02 or s < max(-PRE + .1, -.3 - a):
                continue
            L = d * beat + (.12 if '~' in mk else 0)
            if inst in sampler.VOICES:
                j = chord.setdefault(b, [rng.normal(0, hum), 0])
                s += j[0] + j[1] * (.011 if inst in ('piano', 'harp') else .004)   # 同时按的音不会真的一样齐
                j[1] += 1
                v = float(np.clip(v + rng.normal(0, 2.5), 10, 122))
            if ped:                                                         # 踩踏板：音留到下一小节
                L = max(L, (np.floor(b / 4 + 1e-6) + 1) * 4 * beat - b * beat + .15)
            ev.append((PRE + max(s, -a), L, p, v, mk))
        if not ev:
            continue
        x = np.zeros((n, 2))
        if inst == 'drums':
            for s, L, p, v, _ in ev:
                if p != 'ekick':
                    y, lead = sampler.drum(p, v, rng)
                    sampler.put(x, y, int(round(s * SR)) - lead)
            x += synth.ekick([(s, v) for s, L, p, v, _ in ev if p == 'ekick'], n)
        elif inst == 'fx':
            x = synth.effects([e[:4] for e in ev], n, rng)
        elif inst in synth.NAMES:
            x = synth.pad(inst, [e[:4] for e in ev], n, rng)
        elif inst in SYN:
            x = SYN[inst]([e[:4] for e in ev], n, rng)
        else:
            for s, L, p, v, mk in ev:
                y, lead = sampler.note(inst, p, v, L)
                if '<' in mk or '>' in mk:                                  # 拉弦的渐强渐弱，一个音里面的起伏
                    q = np.clip(np.arange(len(y)) / max(1, int(L * SR)), 0, 1)
                    sh = np.sin(np.pi * q) if '<' in mk and '>' in mk else q if '<' in mk else 1 - q
                    y = y * amp(-13 + 13 * sh)[:, None]
                sampler.put(x, y, int(round(s * SR)) - lead)
        lo, hi, eq = TONE.get(inst, (60, 9000, []))
        x = fx.lp(fx.hp(x, float(o.get('低切', lo))), float(o.get('高切', hi)), 1)
        for f, g, q in eq:
            x = fx.peaking(x, f, g, q)
        w = float(o.get('宽', 0 if 'bass' in inst else .85))
        m, sd = x.mean(1), (x[:, 0] - x[:, 1]) / 2
        x = np.column_stack([m + sd * w, m - sd * w])
        pan = float(o.get('左右', 0)) / 100
        if pan:
            x = x * np.array([np.cos((1 + pan) * np.pi / 4), np.sin((1 + pan) * np.pi / 4)]) * np.sqrt(2)
        if '回声' in o:
            x = fx.pingpong(x, beat * .75, wet_db=float(o['回声']))
        x = fx.reverb(x, fx.room_ir(S['混响'], seed=11 + k), float(o.get('混响', -24 if 'bass' in inst else -12)))
        lv = fx.momentary_max(x[body]) - 5 if inst in ('fx', 'drums') else fx.lufs(x[body])
        if np.isfinite(lv):
            out[t['name']] = x * amp(-22 + float(o.get('音量', 0)) - lv)
    return out


# ------------------------------------------------------------------ 挑错
def check(S, T):
    """写谱时容易犯的错，演奏前先报出来"""
    bad, beat, a, end = [], 60 / S['速度'], S['从'], S['到'] - S['从']
    first = (S['第一拍'] - a) / beat                                          # 这段开头到第一拍，几拍
    inside = lambda b: -first <= b < end / beat - first - .05
    PAD = {'strings', 'cello', 'violins', 'trem', 'trem_hi', 'bass_sus', 'vib_bowed', *synth.NAMES}
    sec = lambda b: f'{S["第一拍"] + b * beat:.1f} 秒'
    long = [(t['name'], b, b + d) for t in T if t['opt']['乐器'] in PAD for b, d, *_ in t['notes'] if d * beat >= 1.2 and inside(b)]
    for b in np.arange(-first, end / beat - first, .5):
        who = {n for n, x, z in long if x <= b < z}
        if len(who) > 1:
            bad.append(f'{sec(b)}同时有 {len(who)} 层长音：{"、".join(sorted(who))}。两层以上很容易难听，留一层')
            break
    held, seen = [(t['name'], b, b + d, p) for t in T if t['opt']['乐器'] not in ('drums', 'fx', 'seq') for b, d, p, *_ in t['notes'] if d >= .75 and inside(b)], set()
    for i, (n1, a1, z1, p1) in enumerate(held):
        for n2, a2, z2, p2 in held[i + 1:]:
            ov, bar = min(z1, z2) - max(a1, a2), int(max(a1, a2) // 4) + 1
            if abs(p1 - p2) in (1, 13) and ov >= 1 and (n1, n2) not in seen:
                seen.add((n1, n2))
                bad.append(f'第 {bar} 小节 {n1} 和 {n2} 差半音，一起响 {ov:.1f} 拍')
    last = int(np.ceil((end / beat - first) / 4 - .25))                       # 这段最后一个（大半个）小节
    say, hits, allb = {}, {}, {}
    for t in T:
        for b, d, p, v, mk in t['notes']:
            if inside(b):
                k = int(b // 4) + 1
                allb.setdefault(k, set()).add((t['name'], round(b % 4, 2), p))
                if t['opt']['乐器'] not in ('drums', 'fx'):
                    hits.setdefault(k, set()).add(round(b * 4))
                    for q in range(k, min(last, int((b + d - .01) // 4) + 1) + 1):
                        say[q] = 1
    empty = [k for k in range(1, last + 1) if k not in say]
    if empty:
        bad.append(f'第 {"、".join(map(str, empty))} 小节没有音乐（只有鼓或全空），别停顿')
    full = [len(hits.get(k, ())) for k in range(1, last + 1)]
    if full and np.mean(full) > 10:
        bad.append(f'平均一小节起音 {np.mean(full):.0f} 次，太满了，会抢话；4 到 9 次合适')
    top = {k: {p % 12 for n, x, p in allb.get(k, ()) if isinstance(p, int) and p >= 48} for k in range(1, last + 1)}    # 低音以上
    stuck = [k for k in range(1, last - 1) if len(top[k]) == 1 and top[k] == top[k + 1] == top[k + 2]]
    if stuck:
        bad.append(f'第 {stuck[0]} 小节起连着 3 小节以上，低音上面只有一个音在敲，像卡带。加一个音，或者让和弦动起来')
    run, k0 = 1, 1
    for k in range(2, last + 1):
        run = run + 1 if allb.get(k) == allb.get(k - 1) else 1
        if run == 9:
            bad.append(f'第 {k - 8} 小节起连着 9 小节以上一模一样，听得出在重复；每 4 到 8 小节加或减一样东西')
    return bad
