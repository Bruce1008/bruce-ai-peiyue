"""查重：新谱和认可过的谱、和这个用户以前的视频、和自己别的段落，像不像。

只存特征（每个小节节奏的指纹、用了哪些乐器），不存谱，所以没得抄。"""
import os, json, time, hashlib, collections
import home

KNOWN = f'{home.SKILL}/scripts/approved.json'      # 认可过的谱
MINE = f'{home.DATA}/作品.json'                    # 这个用户以前出过的整条
KEEP = 20
NAME = dict(piano='钢琴', bass_pizz='低音提琴拨弦', pizz='拨弦', spic='断奏弦乐', cello='大提琴', strings='弦乐', violins='小提琴', trem='震音', trem_hi='高震音',
            bass_sus='低音提琴长音', marimba='马林巴', vibraphone='颤音琴', vib_bowed='弓拉颤音琴', glockenspiel='钟琴', harp='竖琴', pulse_bass='脉冲低音', synth_bass='电子低音', seq='音序')


def h(*x):
    return hashlib.sha1(repr(x).encode()).hexdigest()[:10]


def features(T):
    """-> {'r': {节奏指纹: 几小节}, 'n': {音加节奏的指纹: 几小节}, 'inst': [乐器]}。太常见的节奏（不到三下、匀着打的）不算"""
    R, N, inst = collections.Counter(), collections.Counter(), []
    for t in T:
        kind = t['opt']['乐器']
        if kind == 'fx':
            continue
        if kind != 'drums' and kind not in inst:
            inst.append(kind)
        bars = collections.defaultdict(set)
        for b, _, p, _, _ in t['notes']:
            bars[int(b // 4), p if kind == 'drums' else ''].add((round(b % 4 * 4), 0 if kind == 'drums' else p))
        for ev in bars.values():
            hits = sorted({x for x, _ in ev})
            plain = len(hits) < 3 or len({(y - x) % 16 for x, y in zip(hits, hits[1:] + hits[:1])}) == 1
            if not plain:
                R[h('鼓' if kind == 'drums' else '音', hits)] += 1
            if kind != 'drums' and len(hits) > 2 and (not plain or len({p for _, p in ev}) > 2):
                low = min(p for _, p in ev)
                N[h(sorted((x, p - low) for x, p in ev))] += 1
    return dict(r=dict(R), n=dict(N), inst=sorted(inst))


def share(new, old):
    """新谱里有几成小节的节奏是旧谱里有的，几种"""
    same = [k for k in new['r'] if k in old['r']]
    return sum(new['r'][k] for k in same) / max(1, sum(new['r'].values())), len(same), sum(k in old['n'] for k in new['n'])


def names(inst):
    return '＋'.join(NAME.get(i, i) for i in inst)


def past(video):
    try:
        D = json.load(open(MINE, encoding='utf-8'))
    except (OSError, ValueError):
        return []
    return [x for x in D if x['video'] != video]


def check(sections, video):
    """sections：[(段名, 声部)]。-> 要改的话"""
    F, bad = [(n, features(T)) for n, T in sections], []
    old = [('以前认可过的一份谱', x) for x in json.load(open(KNOWN, encoding='utf-8'))]
    films = past(video)
    old += [(f"以前的视频《{v['title']}》", x) for v in films for x in v['sections']]
    for n, f in F:
        hit = [(s, where) for s, where in ((share(f, x), where) for where, x in old) if s[2] >= 2 or (s[0] >= .4 and (s[1] >= 2 or s[2]))]
        if hit:
            (r, _, k), where = max(hit)
            bad.append(f'查重：{n} 和{where}太像，' + (f'{r:.0%} 的节奏一样' if r >= .4 else f'有 {k} 个小节连音都一样') + '。换节奏、换乐器重写')
    for v in films[-5:]:
        sets = [set(x['inst']) for x in v['sections'] if len(x['inst']) > 1]
        same = [n for n, f in F if len(f['inst']) > 1 and set(f['inst']) in sets]
        if len(same) >= 2 and len(same) * 2 >= len(F):
            bad.append(f"查重：{'、'.join(same)} 用的乐器和以前的视频《{v['title']}》一模一样，换一两件")
    pairs = collections.defaultdict(list)
    for n, f in F:
        for i, a in enumerate(f['inst']):
            for b in f['inst'][i + 1:]:
                pairs[a, b].append(n)
    told = []
    for p, who in sorted(pairs.items(), key=lambda x: -len(x[1])):
        if len(who) >= 4 and len(who) / len(F) >= .4 and not any(set(who) & set(w) for w in told):
            told.append(who)
            bad.append(f"查重：{len(F)} 段里有 {len(who)} 段是{names(p)}（{'、'.join(who)}），听着都差不多。挑不挨着的换乐器")
    return bad


def save(title, video, sections):
    D = past(video) + [dict(title=title, video=video, date=time.strftime('%Y-%m-%d'), sections=[features(T) for _, T in sections])]
    os.makedirs(home.DATA, exist_ok=True)
    json.dump(D[-KEEP:], open(MINE, 'w', encoding='utf-8'), ensure_ascii=False)
