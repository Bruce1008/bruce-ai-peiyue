"""听口播：视频 + 口播稿 -> 每句话从第几秒到第几秒，写进 配乐.json 和 时间表.md"""
import os, re, csv, json, difflib, subprocess
import numpy as np
from scipy import signal
import home, media


# ---------------------------------------------------------------- 人声
def speech(x, sr=16000, gap=.12):
    """有声区间 [[起, 止], ...]。主门限抓元音，低门限把句首的擦音（s、sh、x）补进来。"""
    x = signal.sosfilt(signal.butter(2, 90, 'high', fs=sr, output='sos'), x.ravel())
    h = sr // 200
    n = len(x) // h
    p = np.convolve((x[:n * h].reshape(n, h) ** 2).mean(1), np.ones(3) / 3, 'same')
    e = 10 * np.log10(p + 1e-12)
    floor, top = np.percentile(e, 8), np.percentile(e, 95)
    hi = max(top - 22, floor + 9)
    lo = max(hi - 9, floor + 5)
    d = np.diff(np.r_[0, (e > hi).astype(int), 0])
    reg = []
    for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
        k = a
        while k > 0 and a - k < 40 and e[k - 1] > lo:
            k -= 1
        m = b
        while m < n and m - b < 30 and e[m] > lo:
            m += 1
        if reg and k * h / sr - reg[-1][1] < gap:
            reg[-1][1] = m * h / sr
        else:
            reg.append([k * h / sr, m * h / sr])
    return [[round(a, 3), round(b, 3)] for a, b in reg if b - a > .06]


def film_speech(sp, words):
    """成片里有音效：只认听写出来有字的地方，别的响动不算说话"""
    reg, W = [], [x for x in words if re.search(r'\w', x[2])]
    for (a, _, w), nxt in zip(W, [x[0] for x in W[1:]] + [1e9]):
        n = len(re.findall(r'[一-鿿]', w)) or 1                               # 听写给的字尾不准：算到下一个字，但一个字最多 0.24 秒
        a, b = a - .15, min(max(nxt, a + .1), a + .24 * n + .15) + .1
        if reg and a <= reg[-1][1] + .1:
            reg[-1][1] = max(reg[-1][1], b)
        else:
            reg.append([a, b])
    out = []
    for p, q in sp:
        for a, b in reg:
            u, v = max(p, a), min(q, b)
            if v - u > .06:
                out.append([round(u, 3), round(v, 3)])
    return out


def music_share(x, sr=16000):
    """成片里已经垫了音乐的比例：每 15 秒看最安静的那 5%，垫着音乐就安静不下来。
    量过 20 条成片：有音乐的 0.65–0.91，只有人声和音效的 0–0.05（底噪很大的片子也会偏高）"""
    x = signal.sosfilt(signal.butter(2, 90, 'high', fs=sr, output='sos'), x.ravel())
    h, w = sr // 50, 15 * 50
    n = len(x) // h
    e = 10 * np.log10((x[:n * h].reshape(n, h) ** 2).mean(1) + 1e-12)
    top = np.percentile(e, 75)
    return float(np.mean([np.percentile(e[i:i + w], 5) - top > -29 for i in range(0, max(1, n - w // 2), w)]))


# ---------------------------------------------------------------- 听写
def transcribe(video, work, prompt='', lang='zh'):
    """whisper.cpp 听写，逐字时间 -> [[起, 止, 字]]；结果缓存在工程文件夹"""
    cache = f'{work}/中间文件/听写_{os.path.getsize(video)}.json'
    if os.path.exists(cache):
        return json.load(open(cache, encoding='utf-8'))
    if not os.path.exists(home.MODEL):
        raise SystemExit('缺听写模型。跑 python3 scripts/setup.py --model 下载（574 MB）；或者让用户从剪映导出字幕 .srt，用 --srt 给我，就不用听写')
    os.makedirs(f'{work}/中间文件', exist_ok=True)
    wav, out = f'{work}/中间文件/16k.wav', f'{work}/中间文件/听写'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', video, '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', wav], check=True)
    subprocess.run(['whisper-cli', '-m', home.MODEL, '-l', lang, '-f', wav, '-ojf', '-of', out, '-nfa', '-dtw', 'large.v3.turbo', '-np',
                    '--prompt', '以下是普通话的句子，有标点。' + prompt if lang == 'zh' else prompt], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    raw = json.loads(open(out + '.json', 'rb').read().decode('utf-8', 'surrogateescape'))
    words = []
    for s in raw['transcription']:
        buf, t0 = b'', None
        for k in s['tokens']:
            b = k['text'].encode('utf-8', 'surrogateescape')
            if b.startswith(b'[_'):
                continue
            a = k['t_dtw'] / 100 if k.get('t_dtw', -1) > 0 else k['offsets']['from'] / 1000
            t0 = a if t0 is None else t0
            buf += b
            try:
                txt = buf.decode()
            except UnicodeDecodeError:
                continue
            words.append([round(t0, 3), round(k['offsets']['to'] / 1000, 3), txt])
            buf, t0 = b'', None
    i = 0
    while i < len(words):                                 # 听写偶尔把好几个字堆在同一个时间点：匀开
        j = i
        while j + 1 < len(words) and words[j + 1][0] - words[i][0] < .03:
            j += 1
        n = [len(re.findall(r'\w', w[2])) for w in words[i:j + 1]]
        if sum(n) >= 4 and j + 1 < len(words):
            step, t = min(.2, (words[j + 1][0] - words[i][0]) / (sum(n) + 1)), words[i][0]
            for w, k in zip(words[i:j + 1], n):
                w[0] = round(t, 3)
                t += step * k
        i = j + 1
    json.dump(words, open(cache, 'w', encoding='utf-8'), ensure_ascii=False)
    os.remove(wav)
    os.remove(out + '.json')
    return words


def script_breaks(words, paras):
    """口播稿里有标点的地方，对应到第几个字后面断句（听写漏标点的时候靠它）"""
    A, ia = '', []
    for i, (_, _, w) in enumerate(words):
        c = clean(w)
        A += c
        ia += [i] * len(c)
    B, stop = '', set()
    for p in paras:
        for ch in p['text']:
            c = clean(ch)
            if c:
                B += c
            elif ch in '，。！？；：,.!?;:' and B:
                stop.add(len(B) - 1)
        stop.add(len(B) - 1)
    out = set()
    for m in difflib.SequenceMatcher(None, A, B, autojunk=False).get_matching_blocks():
        for k in range(m.size - 1):                       # 标点两边的字都对上了才算
            if m.b + k in stop and ia[m.a + k] != ia[m.a + k + 1]:
                out.add(ia[m.a + k])
    return out


def sentences(words, sp, breaks=()):
    """按标点和停顿切句；句子的起止对齐到真正的停顿上"""
    gaps = [(a[1], b[0]) for a, b in zip(sp, sp[1:]) if b[0] - a[1] >= .15]
    out, cur, t0 = [], '', None
    for i, (a, b, w) in enumerate(words):
        t0 = a if t0 is None else t0
        cur += w
        nxt = words[i + 1][0] if i + 1 < len(words) else None
        end = bool(re.search(r'[，。！？；,.!?;：:]\s*$', w)) and not re.search(r'\d[.,]$', cur)
        pause = nxt is not None and any(a - .12 <= (g0 + g1) / 2 <= nxt + .12 and g1 - g0 > .33 for g0, g1 in gaps)
        slow = nxt is not None and nxt - a > .24 * max(1, len(re.findall(r'[一-鿿]', w))) + .42      # 下一个字来得太晚：停顿被音效盖住了
        if (end or pause or slow or nxt is None or i in breaks) and cur.strip():
            out.append(dict(t0=t0, t1=b, text=cur.strip(' ，。！？；,.!?;：:')))
            cur, t0 = '', None
    out = [s for s in out if s['text']]
    used = set()
    for a, b in zip(out, out[1:]):
        mid = b['t0']
        c = sorted((abs(np.clip(mid, g0, g1) - mid) + .3 * abs((g0 + g1) / 2 - mid), k) for k, (g0, g1) in enumerate(gaps) if k not in used)
        if c and c[0][0] < .45:
            used.add(c[0][1])
            a['t1'], b['t0'] = gaps[c[0][1]]
            b['pause'] = round(b['t0'] - a['t1'], 3)
        else:
            a['t1'] = b['t0']
    if out and sp:
        out[0]['t0'], out[-1]['t1'] = sp[0][0], sp[-1][1]
    out = [s for s in out if s['t1'] - s['t0'] > .05]
    for i, s in enumerate(out):
        s.update(id=i + 1, t0=round(s['t0'], 3), t1=round(s['t1'], 3))
        s.setdefault('pause', 0)
    return out


# ---------------------------------------------------------------- 口播稿
NOTE = re.compile(r'[（(【\[](?:画面|待补|待核|待查|待定|分镜|备注)[^）)】\]]*[）)】\]]')


def script_paragraphs(path):
    if not path:
        return []
    if path.lower().endswith(('.csv', '.xlsx')):              # 剪辑用的脚本表：只要“口播词”那一列
        if path.lower().endswith('.csv'):
            R = list(csv.reader(open(path, encoding='utf-8-sig', errors='ignore')))
        else:
            import openpyxl
            R = [[str(v or '') for v in r] for r in openpyxl.load_workbook(path, data_only=True).worksheets[0].iter_rows(values_only=True)]
        i = next((i for i, r in enumerate(R) if '口播词' in r), None)
        if i is None:
            raise SystemExit(f'{path} 里没有“口播词”这一列')
        t = '\n'.join(r[R[i].index('口播词')] for r in R[i + 1:] if len(r) > R[i].index('口播词'))
    elif path.lower().endswith(('.rtf', '.doc', '.docx', '.html')):
        t = subprocess.run(['textutil', '-convert', 'txt', '-stdout', path], capture_output=True, check=True).stdout.decode()
    else:
        t = open(path, encoding='utf-8', errors='ignore').read()
    out = []
    for p in re.split(r'\n+', t):
        note = NOTE.findall(p)
        p = NOTE.sub('', p).strip()
        if p:
            out.append(dict(text=p, notes=note))
        elif note and out:
            out[-1]['notes'] += note
    return out


clean = lambda s: re.sub(r'[^\w一-鿿]', '', s).lower()


def align(sent, paras):
    """每句口播属于稿子的第几段（-1 = 稿子里没有，临场加的）"""
    A, ia = '', []
    for i, s in enumerate(sent):
        c = clean(s['text'])
        A += c
        ia += [i] * len(c)
    B, ib = '', []
    for j, p in enumerate(paras):
        c = clean(p['text'])
        B += c
        ib += [j] * len(c)
    vote = [{} for _ in sent]
    for m in difflib.SequenceMatcher(None, A, B, autojunk=False).get_matching_blocks():
        if m.size >= 2:
            for k in range(m.size):
                v = vote[ia[m.a + k]]
                v[ib[m.b + k]] = v.get(ib[m.b + k], 0) + 1
    lab = []
    for s, v in zip(sent, vote):
        n = len(clean(s['text']))
        lab.append(max(v, key=v.get) if v and max(v.values()) >= .4 * n else -1)
    for i in range(1, len(lab) - 1):                      # 夹在同一段中间的临场发挥，归到那一段
        if lab[i] == -1 and lab[i - 1] != -1:
            nx = next((x for x in lab[i:] if x != -1), -1)
            lab[i] = lab[i - 1] if nx == lab[i - 1] else lab[i]
    return lab


def timeline(path):
    """分镜时间线 -> 切点秒数。认 .srt、带 start 字段的 .json、第一列是时间的 .csv/.txt"""
    t = open(path, encoding='utf-8-sig').read()
    sec = lambda s: sum(float(x.replace(',', '.')) * 60 ** k for k, x in enumerate(reversed(s.split(':'))))
    if path.lower().endswith('.json'):
        d = json.loads(t)
        d = d if isinstance(d, list) else next(v for v in d.values() if isinstance(v, list))
        return sorted(float(r.get('start', r.get('t', 0))) for r in d)
    if path.lower().endswith('.srt'):
        return sorted(sec(m) for m in re.findall(r'([\d:,]+) -->', t))
    return sorted(sec(m) for m in re.findall(r'^\s*"?([\d:.]+)', t, re.M))


def read_srt(path):
    t = open(path, encoding='utf-8-sig', errors='ignore').read().replace('\r', '')
    sec = lambda s: sum(float(x.replace(',', '.')) * 60 ** k for k, x in enumerate(reversed(s.split(':'))))
    out = []
    for a, b, txt in re.findall(r'([\d:,.]+)\s*-->\s*([\d:,.]+).*\n((?:.+\n?)*)', t):
        txt = re.sub(r'<.*?>', '', txt).replace('\n', ' ').strip()
        if txt:
            out.append(dict(id=len(out) + 1, t0=sec(a), t1=sec(b), text=txt, pause=round(sec(a) - out[-1]['t1'], 3) if out else 0))
    return out


def listen(video, work, script=None, srt=None, cuts=None, clean=False, lang='zh'):
    os.makedirs(work, exist_ok=True)
    picture, dur = media.probe(video)
    paras = script_paragraphs(script)
    x = media.decode(video, 16000, 1)
    sp = speech(x)
    if srt:
        sent = read_srt(srt)
        words = [[s['t0'], s['t1'], s['text']] for s in sent]
        sp = [[round(max(p, s['t0'] - .1), 3), round(min(q, s['t1'] + .1), 3)] for p, q in sp for s in sent if min(q, s['t1'] + .1) - max(p, s['t0'] - .1) > .06]
    else:
        terms = '、'.join(dict.fromkeys(re.findall(r'[A-Za-z][A-Za-z ]{2,20}[A-Za-z]', ' '.join(p['text'] for p in paras))))[:120]
        words = transcribe(video, work, terms, lang)
        if not clean:
            sp = film_speech(sp, words)                       # 成片里有音效：只认有字的地方
        sent = sentences(words, sp, script_breaks(words, paras))
    if not sent or not sp:
        raise SystemExit('没听到人说话。是不是给错了文件？')
    lab = align(sent, paras) if paras else [-1] * len(sent)
    music = music_share(x)
    d = dict(video=os.path.abspath(video), script=os.path.abspath(script) if script else None, picture=picture, duration=round(dur, 3), clean=clean,
             has_music=music >= .4, cuts=timeline(cuts) if cuts else [], sentences=[dict(s, para=l + 1) for s, l in zip(sent, lab)], speech=sp)
    json.dump(d, open(f'{work}/配乐.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    L = [f'# 时间表：{os.path.basename(video)}，{dur:.1f} 秒', '', '起–止（秒）｜前面停多久｜口播稿第几段｜说了什么（听写的，错字以口播稿为准）', '']
    for s in d['sentences']:
        L.append(f"{s['t0']:7.2f}–{s['t1']:7.2f}｜{s['pause']:.2f}｜{s['para'] or '-'}｜{s['text']}")
    if d['cuts']:
        L += ['', '分镜切点（秒）：' + '、'.join(f'{t:.2f}' for t in d['cuts'])]
    open(f'{work}/时间表.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    if d['has_music']:
        print(f'\n注意：这条视频里好像已经有音乐了（{music:.0%} 的时间安静不下来，背景噪音大也会这样）。再配会打架，先问用户要没配乐的版本。')
