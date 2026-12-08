"""视频配乐

  python3 peiyue.py doctor                                    这台电脑还缺什么
  python3 peiyue.py listen 视频 --work 工程 --script 口播稿   听口播，出时间表（--srt 字幕 就不用听写；--cuts 分镜时间线；--clean 没修过的原始口播）
  python3 peiyue.py table 工程 --draft 分段.txt               出脚本表（Excel），给用户改每段的情绪；还没口播就加 --script 口播稿
  python3 peiyue.py table 工程                                读用户改完的脚本表；用户嘴上说要改，用 --set 3 情绪=压抑 音乐=不放
  python3 peiyue.py tempo 起 止 [中间要卡的秒...] --bpm 120   找一个速度，让重拍落在这些时间点上
  python3 peiyue.py render 工程 --range 23 35                 出一段试听
  python3 peiyue.py render 工程                               出整条
  python3 peiyue.py beats 工程 [--fps 30]                     出卡点表，给做动效的人用
  python3 peiyue.py own 工程 --bgm 音乐.mp3                   自带音乐：照脚本表换段；自己定就加 --cuts 0:3 23.4:0 41.2:5（秒:强度 1–5，0 是不放）
  python3 peiyue.py try 谱.txt --out 声音.wav                 只听一份谱，不配口播；不写谱，就把乐器挨个响一遍（试音）
"""
import sys, os, json, glob, argparse, subprocess, shutil
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import home


def doctor():
    ok = True

    def row(good, name, fix):
        nonlocal ok
        ok &= good
        print(f'{"✓" if good else "✗"} {name}' + ('' if good else f'  -> {fix}'))

    row(sys.version_info >= (3, 9), f'Python {sys.version.split()[0]}', '要 3.9 以上')
    for m in ('numpy', 'scipy', 'pyloudnorm', 'openpyxl'):
        try:
            __import__(m)
            row(True, m, '')
        except ImportError:
            row(False, m, '跑 python3 scripts/setup.py')
    for c, fix in (('ffmpeg', 'brew install ffmpeg'), ('ffprobe', 'brew install ffmpeg'), ('curl', '系统自带，没有就装一个')):
        row(bool(shutil.which(c)), c, fix)
    whisper = bool(shutil.which('whisper-cli')) and os.path.exists(home.MODEL)
    print(f'{"✓" if whisper else "·"} 听写' + ('' if whisper else '（可以不装：有字幕 .srt 就用不上。要装：brew install whisper-cpp，再跑 python3 scripts/setup.py --model）'))
    if ok:
        import sampler
        miss = [p for p in sampler.BASE if any(not os.path.exists(f"{sampler.ROOT}/{sampler.M[p]['lib']}/{f['path']}") for f in sampler.M[p]['files'])]
        row(not miss, '乐器录音', '跑 python3 scripts/setup.py')
    print('数据放在', home.DATA)
    sys.exit(0 if ok else 1)


def wav24(path, x):
    """24 位 WAV，剪映、达芬奇都认"""
    import numpy as np
    pcm = (np.clip(x, -1, 1 - 1e-7) * 2 ** 31).astype('<i4').tobytes()
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 's32le', '-ar', '48000', '-ac', '2', '-i', '-', '-c:a', 'pcm_s24le', path], input=pcm, check=True)


def open_work(work, force=False):
    p = f'{work}/配乐.json'
    if not os.path.exists(p):
        raise SystemExit(f'{work} 里没有 配乐.json：先跑 listen')
    d = json.load(open(p, encoding='utf-8'))
    if not os.path.exists(d['video']):
        raise SystemExit(f"找不到视频 {d['video']}：挪过地方就重跑 listen")
    if d['has_music'] and not force:
        raise SystemExit('视频里好像已经有音乐，再配会打架。换一条没配乐的；确定没有，加 --force')
    return d


def tempo(points, bpm, spread):
    """最早的点是这段的第一拍，最晚的是下一段的第一拍，中间的尽量落在重拍上"""
    points = sorted(points)
    a, b, mid = points[0], points[-1], points[1:-1]
    c = []
    for half in range(1, 400):                                   # 半小节半小节地试
        v = 120 * half / (b - a)
        if abs(v / bpm - 1) <= spread:
            e = []
            for p in mid:
                k = (p - a) * v / 60
                best = min((abs(k / u - round(k / u)) * u * 60 / v + w, u, (round(k / u) * u - k) * 60 / v) for u, w in ((4, 0), (2, .04), (1, .10)))
                e.append((p, best[1], best[2]))
            c.append((sum(abs(x[2]) + {4: 0, 2: .04, 1: .1}[x[1]] for x in e) + (.1 if half % 2 else 0) + abs(v / bpm - 1), v, half / 2, e))
    if not c:
        raise SystemExit(f'{b - a:.2f} 秒在 {bpm} 附近凑不成整小节：放宽 --spread，或换个 --bpm')
    for _, v, n, e in sorted(c)[:5]:
        where = lambda p, u, x: f"第 {int(((p - a + x) * v / 60 + .01) // 4) + 1} 小节" + ('头' if u == 4 else '中间' if u == 2 else f'第 {int(((p - a + x) * v / 60 + .01) % 4) + 1} 拍')
        print(f'速度 {v:.2f}  第一拍 {a:g}  共 {n:g} 小节' + ''.join(f'；{p:g} 秒在{where(p, u, x)}（差 {x * 1000:+.0f} 毫秒）' for p, u, x in e))


def build(d, parts, n):
    """照谱演奏，把每段放到整条时间线上"""
    import numpy as np
    import play, fx
    bus, sfx, warn = np.zeros((n, 2)), np.zeros((n, 2)), []
    for S, T in parts:
        warn += [f"{S['文件']}：{w}" for w in play.check(S, T)]
        kinds = {t['name']: t['opt']['乐器'] for t in T}
        for name, x in play.play(S, T).items():
            end = play.PRE + S['到'] - S['从']                     # 到点以后余音收掉；写了“收”，到点以前就慢慢淡完
            k = int((end - S['收']) * fx.SR)
            z = int(end * fx.SR) if S['收'] else len(x)
            x[k:z] *= np.cos(np.linspace(0, np.pi / 2, z - k))[:, None] ** 2
            x[z:] = 0
            at = int(round((S['从'] - play.PRE) * fx.SR))
            import sampler
            sampler.put(sfx if kinds[name] == 'fx' else bus, x, at)
        print(f"  {S['从']:7.2f}–{S['到']:7.2f}  {S['文件']}", flush=True)
    return bus, sfx, warn


def export(work, d, M, secs, rng, warn, title):
    import numpy as np
    import fx, media
    SR, dur = fx.SR, d['duration']
    a, b = rng or (0, dur)
    i, j = int(a * SR), min(len(M['voice']), int(round(b * SR)))
    cut = lambda x: x[i:j]
    out = f"{work}/{'试听' if rng else '成品'}"
    os.makedirs(f'{work}/中间文件', exist_ok=True)
    os.makedirs(out, exist_ok=True)
    name = os.path.splitext(os.path.basename(d['video']))[0] + (f'_{a:g}到{b:g}秒' if rng else '')
    mast = fx.to_lufs(cut(M['voice']) + cut(M['bgm']), -14, -2.2)
    tmp = f'{work}/中间文件/master.wav'
    wav24(tmp, mast)
    wav24(f'{out}/{name}_音乐.wav', fx.to_lufs(cut(M['flat']), -16, -1.5))
    files = [f'{name}_音乐.wav']
    if d['picture']:
        ext = '.mov' if d['video'].lower().endswith('.mov') else '.mp4'
        full = f'{out}/{name}_带配乐{ext if not rng else ".mp4"}'
        subprocess.run(['ffmpeg', '-v', 'error', '-y'] + (['-ss', str(a), '-t', str(b - a)] if rng else []) + ['-i', d['video'], '-i', tmp, '-map', '0:v:0', '-map', '1:a']
                       + (['-c:v', 'libx264', '-crf', '21', '-preset', 'veryfast', '-pix_fmt', 'yuv420p'] if rng else ['-c:v', 'copy'])
                       + ['-c:a', 'aac', '-b:a', '256k', '-movflags', '+faststart', full], check=True)
    else:
        full = f'{out}/{name}_带配乐.wav'
        wav24(full, mast)
    files.insert(0, os.path.basename(full))
    if not rng:                                                   # 垫底音乐：音量已经压好，直接放在视频原声下面
        orig = fx.lufs(media.decode(d['video'], SR, 2))
        wav24(f'{out}/{name}_垫底音乐.wav', cut(M['bgm']) * fx.amp(orig + 16))
        files.append(f'{name}_垫底音乐.wav')
    os.remove(tmp)
    got = media.decode(full, SR, 2)
    L = [f'# 检查表：{title}', '', f'- 时长：{media.probe(full)[1]:.2f} 秒（应该 {b - a:.2f}）', f'- 整体响度：{fx.lufs(got):.1f} LUFS（目标 -14）', f'- 真峰值：{fx.true_peak_db(got):.1f} dBTP（不超过 -1）', '']
    t = np.arange(len(M['voice'])) / SR
    talk = np.zeros(len(t), bool)
    for x, y in d['speech']:
        talk[int(x * SR):int(y * SR)] = True
    starts = sorted([s['t0'] for s in d['sentences']] + [s['t1'] for s in d['sentences']])
    L += ['| 段落 | 起–止 | 说话时音乐比人声低 | 第一拍离最近的开口或收口 |', '|---|---|---|---|']
    kv, kb = (fx.kweight(M['voice']) ** 2).sum(1), (fx.kweight(M['bgm']) ** 2).sum(1)
    for s in secs:
        if s['end'] <= a or s['start'] >= b:
            continue
        m = talk & (t >= s['start']) & (t < s['end'])
        gap = f'{10 * np.log10(kv[m].mean() / (kb[m].mean() + 1e-12)):.0f} dB' if m.sum() > .5 * SR else '没人说话'
        near = min(starts, key=lambda x: abs(x - s['first'])) - s['first']
        L.append(f"| {s['name']} | {s['start']:.2f}–{s['end']:.2f} | {gap} | {-near * 1000:+.0f} 毫秒 |")
    if warn:
        L += ['', '要留意：', ''] + [f'- {w}' for w in warn]
    open(f'{work}/中间文件/检查表{"_试听" if rng else ""}.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L[2:]))
    print('\n出好了，在 ' + out)
    for f in files:
        print('  ' + f)


def render(a):
    import numpy as np
    import play, mix, fx, alike, table
    d = open_work(a.work, a.force)
    dur = d['duration']
    P = play.load(f'{a.work}/谱', dur)
    edge = [0.0] + [t for S, _ in P for t in (S['从'], S['到'])] + [dur]
    quiet = [(x, y) for x, y in zip(edge[::2], edge[1::2]) if y - x > .3]
    if quiet:
        print(f"不配乐：{'、'.join(f'{x:.1f}–{y:.1f}' for x, y in quiet)} 秒，占全片 {sum(y - x for x, y in quiet) / dur:.0%}")
    warn = [f"{x['文件']} 和 {y['文件']} 重叠了 {x['到'] - y['从']:.2f} 秒" for x, y in zip([s for s, _ in P], [s for s, _ in P[1:]]) if x['到'] - y['从'] > .05]
    rng = [max(0, a.range[0]), min(dur, a.range[1])] if a.range else None
    Q = [(S, T) for S, T in P if not rng or (S['到'] > rng[0] - 2 and S['从'] < rng[1])]
    if not Q:
        raise SystemExit('这个时间段里没有谱')
    for S, _ in Q:
        if sum(x.lstrip().startswith('//') for x in open(f"{a.work}/谱/{S['文件']}", encoding='utf-8')) < 3:
            warn.append(f"{S['文件']}：没写想法。先照思路卡写那四句话（感觉、起伏、人手、落点），再照着改谱")
    named = [(S.get('标题', S['文件']).split('：')[0], T) for S, T in Q]
    same = alike.check(named, d['video'])
    print('查重：' + (f'{len(same)} 条要改，见下面' if same else '没有太像的'))
    warn += same + table.check(a.work, [S for S, _ in Q], d['sentences'], rng)
    v = mix.voice(d['video'], dur, d['clean'])
    bus, sfx, w = build(d, Q, len(v))
    secs = [dict(name=S.get('标题', S['文件']), start=S['从'], end=S['到'], first=S['第一拍'], power=S['强度']) for S, _ in Q]
    export(a.work, d, mix.mix(bus, sfx, secs, d['speech'], v, a.music), secs, rng, warn + w, os.path.basename(d['video']))
    if not rng:
        alike.save(os.path.splitext(os.path.basename(d['video']))[0], d['video'], named)        # 以后的视频和这条比


def own_music(a):
    import numpy as np
    import own, mix, table
    d = open_work(a.work, a.force)
    cuts = a.cuts or table.cuts(a.work, d['sentences']) or ['0:3']
    segs = sorted((dict(start=float(x.split(':')[0]), power=float((x.split(':') + ['3'])[1])) for x in cuts), key=lambda s: s['start'])
    segs[0]['start'] = 0.0
    if not any(s['power'] > 0 for s in segs):
        raise SystemExit('脚本表里每一段都写着不放音乐')
    print('换段（秒:强度，0 是不放）：' + ' '.join(cuts))
    x, bpm, jumps = own.arrange(a.bgm, segs, d['duration'], a.use, a.bpm, a.downbeat)
    v = mix.voice(d['video'], d['duration'], d['clean'])
    x = mix.fit(x, len(v))
    print(f'音乐速度 {bpm:.1f}；接缝（视频第几秒 -> 音乐第几秒）：' + '、'.join(f'{t:.1f}->{q:.1f}' for t, q in jumps))
    secs = [dict(name=f'第 {i + 1} 段', start=s['start'], end=e, first=s['start'], power=s['power']) for i, (s, e) in enumerate(zip(segs, [s['start'] for s in segs[1:]] + [d['duration']])) if s['power'] > 0]
    export(a.work, d, mix.mix(x, np.zeros_like(x), secs, d['speech'], v, a.music), secs, a.range, [], os.path.basename(d['video']))


def beats(a):
    import play
    d = json.load(open(f'{a.work}/配乐.json', encoding='utf-8'))
    pts, builds, RANK = {}, [], '重中轻'

    def add(t, lv, what):
        f = int(round(t * a.fps))
        if 0 <= t < d['duration'] - .05 and (f not in pts or RANK.index(lv) < RANK.index(pts[f]['level'])):
            pts[f] = dict(t=round(t, 3), frame=f, level=lv, what=what)

    P = play.load(f'{a.work}/谱', d['duration'])
    for (S, T), nxt in zip(P, [s['从'] for s, _ in P[1:]] + [1e9]):
        beat, t0, name = 60 / S['速度'], S['第一拍'], S.get('标题', S['文件'])
        on, loud = {}, set()                                     # 只标谱上真有声音的地方
        for t in T:
            mine = sorted((t0 + b * beat, n, p, v, b) for b, n, p, v, _ in t['notes'] if S['从'] <= t0 + b * beat < S['到'] - .02)
            for x, n, p, v, b in mine:
                if p in ('riser', 'reverse'):
                    builds.append(dict(start=round(x, 3), end=round(x + n * beat, 3)))
                    continue
                on[round(b * 4)] = x
                if p in ('impact', 'boom', 'cym'):
                    add(x, '重', '音乐砸下来')
                elif t['opt']['乐器'] == 'drums' and v >= 100 and p not in ('hat', 'ghost', 'clave', 'clave2'):
                    loud.add(round(b * 4))
            if mine and t['opt']['乐器'] not in ('drums', 'fx'):
                few = len({x for x, *_ in mine}) <= 3             # 整段只响两三下的，多半是专门点在字上的
                for x in sorted({x for x, *_ in mine})[:3 if few else 1]:
                    add(x, '中', f"{'点一下' if few else '加进来'}：{t['name']}")
        if not on:
            continue
        add(on[min(on)], '重', f'音乐进来：{name}')
        if nxt - S['到'] > .5:                                    # 后面空着，才算收住
            add(on[max(on)], '重', f'音乐收住：{name}')
        for k, x in on.items():
            if k % 16 == 0 or k in loud:
                add(x, '中', f'第 {k // 16 + 1} 小节' + ('开头' if k % 16 == 0 else '一下重的'))
            elif k % 4 == 0:
                add(x, '轻', f'第 {k // 16 + 1} 小节第 {k % 16 // 4 + 1} 拍')
    rows = [pts[f] for f in sorted(pts)]
    how = ['动作落定的那一帧对准 t，不是动作开始：动作长 0.4 秒，就从 t - 0.4 开始。', '重：整页切换、主角落地，一段一两个。中：新元素进场。轻：小图标、数字、划线。',
           '蓄力：音乐在往上推，镜头推近、元素聚拢，到 end 那一刻放开。', '先看口播内容决定放什么，再从表里挑时间。和说到的那个字差 0.2 秒以上就照字走，别硬凑。']
    json.dump(dict(fps=a.fps, how=how, points=rows, builds=builds), open(f'{a.work}/卡点表.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'{len(rows)} 个卡点 -> {a.work}/卡点表.json。最要紧的：')
    for r in rows:
        if r['level'] == '重':
            print(f"  {r['t']:7.2f} 秒（第 {r['frame']} 帧）{r['what']}")


def try_score(a):
    import play, fx
    import numpy as np
    if not a.score:                                              # 试音：一件乐器一小节，听到就是装好了
        a.score = a.out + '.试音.txt'
        with open(a.score, 'w', encoding='utf-8') as f:
            f.write('速度 100\n第一拍 0.1\n')
            for k, (i, p) in enumerate((('piano', 'C4 E4 G4 C5'), ('pizz', 'C4 E4 G4 C5'), ('bass_pizz', 'C2 E2 G2 C3'), ('spic', 'C3 E3 G3 C4'), ('cello', 'C3 E3 G3 C4'), ('marimba', 'C4 E4 G4 C5')), 1):
                f.write(f'[{i}] 乐器={i}\n{k} mf ' + ' '.join(f'{x}/4' for x in p.split()) + '\n')
            f.write('[drums] 乐器=drums\n7 kick X...\n7 cajon ....X...\n7 frame ........X...\n7 clap ............X...\n')
        S, T = play.parse(a.score)
        os.remove(a.score)
        S['标题'] = '试音'
    else:
        S, T = play.parse(a.score)
    S.setdefault('从', 0.0)
    S['第一拍'] = S['从'] if S['第一拍'] is None else S['第一拍']
    last = max(b + n for t in T for b, n, *_ in t['notes'])
    S['到'] = S['从'] + a.seconds if a.seconds else S.get('到', S['第一拍'] + np.ceil(last / 4) * 240 / S['速度'])
    for w in [] if S.get('标题') == '试音' else play.check(S, T):
        print('要留意：' + w)
    x = fx.glue(fx.hp(sum(play.play(S, T).values()), 32), -22, 1.6)[int(play.PRE * fx.SR):]
    k = int(play.TAIL * fx.SR)
    x[-k:] *= np.cos(np.linspace(0, np.pi / 2, k))[:, None] ** 2
    wav24(a.out, fx.to_lufs(x, -16, -1.5))
    print(f'出好了：{a.out}，{len(x) / fx.SR:.1f} 秒')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('doctor')
    p = sub.add_parser('listen'); p.add_argument('video'); p.add_argument('--work', required=True)
    for k in ('--script', '--srt', '--cuts'):
        p.add_argument(k)
    p.add_argument('--clean', action='store_true', help='没修过的原始口播：低切、轻压缩、去底噪'); p.add_argument('--lang', default='zh')
    p = sub.add_parser('tempo'); p.add_argument('points', nargs='+', type=float); p.add_argument('--bpm', type=float, default=120); p.add_argument('--spread', type=float, default=.06)
    r, o = sub.add_parser('render'), sub.add_parser('own')
    for p in (r, o):
        p.add_argument('work'); p.add_argument('--range', nargs=2, type=float, help='只出这几秒，试听用'); p.add_argument('--music', type=float, default=0, help='音乐整体大几 dB（负数是小）'); p.add_argument('--force', action='store_true')
    o.add_argument('--bgm', required=True); o.add_argument('--cuts', nargs='+', help='秒:强度，0 是不放；不写就照脚本表'); o.add_argument('--use', nargs=2, type=float, help='只用音乐的第几秒到第几秒')
    o.add_argument('--bpm', type=float); o.add_argument('--downbeat', type=float, help='任意一个小节头在音乐的第几秒，和 --bpm 一起给就不自动识别')
    p = sub.add_parser('beats'); p.add_argument('work'); p.add_argument('--fps', type=float, default=30)
    p = sub.add_parser('table'); p.add_argument('work'); p.add_argument('--draft'); p.add_argument('--script'); p.add_argument('--redo', action='store_true'); p.add_argument('--set', nargs='+')
    p = sub.add_parser('try'); p.add_argument('score', nargs='?'); p.add_argument('--out', required=True); p.add_argument('--seconds', type=float)
    a = ap.parse_args()
    if a.cmd == 'doctor':
        doctor()
    elif a.cmd == 'tempo':
        if len(set(a.points)) < 2:
            raise SystemExit('至少给两个时间点：起、止')
        tempo(a.points, a.bpm, a.spread)
    else:
        for f in (getattr(a, k, None) for k in ('video', 'script', 'srt', 'cuts', 'bgm', 'score', 'draft')):
            if isinstance(f, str) and not os.path.isfile(f):
                raise SystemExit(f'找不到文件：{f}')
        try:
            import numpy, scipy, pyloudnorm, openpyxl  # noqa
        except ImportError as e:
            raise SystemExit(f'缺 {e.name}：先跑 python3 scripts/setup.py')
        if a.cmd == 'listen':
            import listen
            listen.listen(a.video, a.work, a.script, a.srt, a.cuts, a.clean, a.lang)
        elif a.cmd == 'table':
            import table
            table.main(a)
        else:
            {'render': render, 'own': own_music, 'beats': beats, 'try': try_score}[a.cmd](a)


if __name__ == '__main__':
    main()
