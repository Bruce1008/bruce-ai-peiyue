"""脚本表：每一段的口播词、情绪、放不放音乐，一张 Excel，用户随便改，改完照它写谱。

  出表：agent 写 分段.txt，一行一段：开头几个字｜情绪｜音乐｜打算怎么配
  读表：用户改完再读回来，告诉 agent 改了哪里
  核对：render 的时候看谱和表对不对得上"""
import os, re, json, time, shutil, difflib
import listen

NAME = '配乐脚本表.xlsx'
COLS = ['段', '时间', '口播词', '情绪', '音乐', 'AI 打算怎么配', '你的意见']
LOUD = {'不放': 0, '很轻': 1, '轻': 2, '正常': 3, '明显': 4, '最强': 5}
MOODS = [  # 情绪、听起来、适合、思路卡、底色
    ('悬疑', '暗、空，让人等着', '抛问题、卖关子，答案出来之前', '悬着', 'E4E0F0'),
    ('紧张', '一层层加上来，越来越紧', '连着抛事实，矛盾越来越大', '推着走', 'F8DCD4'),
    ('科技感', '电子、冷、像机器', '科技新闻的开头，讲 AI、讲数据', '科技', 'D9E8F7'),
    ('振奋', '先冲上来，再砸下去', '好消息揭晓，全片最高点', '振奋', 'FCE3C4'),
    ('压抑', '又慢又沉，往下压', '出大事、坏消息、全场震惊', '炸了', 'DADADF'),
    ('俏皮', '一蹦一跳，中间留缝', '段子、反转、滑稽，打比方的讲解', '俏皮', 'FFF1B8'),
    ('好奇', '轻，稀，往前走', '带着观众看一个东西怎么回事', '好奇', 'E0F2DC'),
    ('沉稳', '稳，不评价', '报新闻、报人物、交代背景', '播报', 'E8EAED'),
    ('拽', '大摇大摆，爱答不理', '有人不服，抬杠', '拽', 'F0E2D0'),
    ('轻松', '松快，有烟火气', '美食、日常、逛街', '松快', 'E6F4E1'),
    ('温暖', '慢，一两件乐器', '讲人，讲感受', '温暖', 'FBE4E4'),
    ('感伤', '慢，更空，更低', '离别、遗憾', '温暖', 'E3E6F0'),
    ('开阔', '远处慢慢近，然后打开', '旅行、风景、追梦', '开阔', 'DDF0F2'),
    ('释然', '松一口气，变亮', '难题讲完，转到办法', '松口气', 'E9F5EC'),
    ('期待', '等着，最后落稳', '收尾、展望', '收尾', 'FDF0DD'),
]
CARD = {m[0]: m[3] for m in MOODS}
TIP = '黄色三列随便改：情绪和音乐点格子右边的小箭头选，也可以自己打字（比如 悬疑+紧张）。想拆一段，就插一行，把后半截口播词剪过去。改完按 ⌘S 存一下，跟 AI 说“改好了”。'


def xl():
    try:
        import openpyxl
        return openpyxl
    except ImportError:
        raise SystemExit('缺 openpyxl：先跑 python3 scripts/setup.py')


def project(work):
    p = f'{work}/配乐.json'
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else {}


# ------------------------------------------------------------------ 时间
def times(rows, sents):
    """每段口播词在第几秒：拿字去对听写的句子 -> [(起, 止) 或 None]"""
    A, at = '', []
    for s in sents:
        c = listen.clean(s['text'])
        for k in range(len(c)):
            w = (s['t1'] - s['t0']) / len(c)
            at.append((s['t0'] if k < 3 else s['t0'] + w * k, s['t1'] if k >= len(c) - 3 else s['t0'] + w * (k + 1)))
        A += c
    B, ib = '', []
    for j, r in enumerate(rows):
        c = listen.clean(r['口播词'])
        B += c
        ib += [j] * len(c)
    got = [[] for _ in rows]
    for m in difflib.SequenceMatcher(None, A, B, autojunk=False).get_matching_blocks():
        if m.size >= 2:
            for k in range(m.size):
                got[ib[m.b + k]].append(m.a + k)
    out = [(round(at[g[0]][0], 2), round(at[g[-1]][1], 2)) if g else None for g in got]
    last = None
    for i, t in enumerate(out):                           # 后一段开口，前一段就算完
        if t and last is not None and out[last][1] > t[0]:
            out[last] = (out[last][0], t[0])
        last = i if t else last
    return out


def clock(t):
    return '' if not t else '–'.join(f'{int(x // 60)}:{x % 60:02.0f}' if round(x % 60) < 60 else f'{int(x // 60) + 1}:00' for x in t)


# ------------------------------------------------------------------ 出表
def draft(path, paras, sents):
    """分段.txt -> 一行一段，口播词从稿子里切"""
    head = lambda t: len(listen.clean(t)) <= 12 and not re.search('[，。！？；：、,.!?;:…]', t)            # 小标题，不念的
    raw = '\n'.join(p['text'] for p in paras if len(paras) == 1 or not head(p['text'])) or '，'.join(s['text'] for s in sents)
    if not raw:
        raise SystemExit('没有口播稿：加 --script 口播稿，或者先跑 listen')
    pos = [i for i, ch in enumerate(raw) if listen.clean(ch)]
    flat = ''.join(listen.clean(raw[i]) for i in pos)
    rows, at = [], 0
    for n, s in enumerate(open(path, encoding='utf-8'), 1):
        s = s.strip()
        if not s or s.startswith(('#', '//')):
            continue
        f = [x.strip() for x in re.split('[｜|]', s)] + [''] * 3
        k = flat.find(listen.clean(f[0]), at) if listen.clean(f[0]) else -1
        if k < 0:
            raise SystemExit(f'{path} 第 {n} 行：口播稿里（上一段后面）找不到“{f[0]}”。照稿子原样写开头几个字')
        if f[2] not in LOUD:
            raise SystemExit(f'{path} 第 {n} 行：音乐要写 {"、".join(LOUD)} 里的一个，这里是“{f[2]}”')
        if not f[1]:
            raise SystemExit(f'{path} 第 {n} 行：没写情绪。不放音乐的也要写，用户可能想放')
        rows.append(dict(k=k, 情绪=f[1], 音乐=f[2], 打算=f[3], 意见=''))
        at = k + 1
    if not rows:
        raise SystemExit(f'{path} 里一段都没有')
    rows[0]['k'] = 0
    for r, b in zip(rows, [x['k'] for x in rows[1:]] + [None]):
        r['口播词'] = re.sub(r'\s*\n\s*', '\n', raw[pos[r.pop('k')]:pos[b] if b else None]).strip()
    return rows


def write(work, rows, T):
    X = xl()
    from openpyxl.styles import Font as F, PatternFill, Alignment, Border, Side
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.formatting.rule import FormulaRule
    Font = lambda **k: F(name='PingFang SC', **k)
    fill = lambda c: PatternFill('solid', start_color=c, end_color=c)
    W = X.Workbook()
    s, m = W.active, W.create_sheet('情绪说明')
    s.title = '脚本表'
    line = Border(*[Side(style='thin', color='D9D9DE')] * 4)
    s.append([TIP])
    s.merge_cells('A1:G1')
    s['A1'].alignment, s['A1'].font = Alignment(wrap_text=True, vertical='center'), Font(size=12, color='6E6E73')
    s.row_dimensions[1].height = 40
    s.append(COLS)
    for r, t in zip(rows, T):
        s.append([len(list(s.rows)) - 1, clock(t), r['口播词'], r['情绪'], r['音乐'], r['打算'], r['意见']])
    for c, w in zip('ABCDEFG', (6, 13, 56, 15, 10, 34, 30)):
        s.column_dimensions[c].width = w
    for c in s[2]:
        c.font, c.fill, c.border = Font(bold=True, size=13), fill('FFE08A' if c.column in (4, 5, 7) else 'EDEDF0'), line
        c.alignment = Alignment(horizontal='center', vertical='center')
    s.row_dimensions[2].height = 26
    end = len(rows) + 2
    for row in s.iter_rows(min_row=3, max_row=end):
        for c in row:
            c.font = Font(size=13, bold=c.column == 4, color='6E6E73' if c.column in (1, 2, 6) else '1D1D1F')
            c.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center' if c.column in (1, 2, 4, 5) else 'left')
            c.border = line
            if c.column == 7:
                c.fill = fill('FFFBEA')
        n = max(sum(-(-max(1, len(x)) // 24) for x in row[2].value.split('\n')), -(-len(row[5].value or '') // 14), 2)
        s.row_dimensions[row[0].row].height = min(400, 19 * n + 12)
    for col, src, tip in (('D', f"'情绪说明'!$A$2:$A${len(MOODS) + 1}", '选一个，或者自己打字。两种混着就写 悬疑+紧张'), ('E', '"' + ','.join(LOUD) + '"', '不放 = 这段没有音乐')):
        v = DataValidation(type='list', formula1=src, allow_blank=True, showErrorMessage=False, showInputMessage=True, promptTitle='可以改', prompt=tip)
        v.add(f'{col}3:{col}{end + 60}')
        s.add_data_validation(v)
    s.conditional_formatting.add(f'A3:F{end + 60}', FormulaRule(formula=['$E3="不放"'], font=F(color='A0A0A6', italic=True), fill=fill('F5F5F7'), stopIfTrue=True))
    for x in MOODS:
        s.conditional_formatting.add(f'D3:D{end + 60}', FormulaRule(formula=[f'LEFT($D3,{len(x[0])})="{x[0]}"'], fill=fill(x[4])))
    s.freeze_panes = 'A3'
    s.sheet_view.zoomScale = 110
    m.append(['情绪', '听起来', '适合'])
    for x in MOODS:
        m.append(x[:3])
    for c, w in zip('ABC', (12, 34, 44)):
        m.column_dimensions[c].width = w
    for i, row in enumerate(m.iter_rows()):
        for c in row:
            c.font, c.border, c.alignment = Font(size=13, bold=i == 0 or c.column == 1), line, Alignment(vertical='center', wrap_text=True)
            if i == 0 or c.column == 1:
                c.fill = fill('EDEDF0' if i == 0 else MOODS[i - 1][4])
        m.row_dimensions[i + 1].height = 24
    W.save(f'{work}/{NAME}')


# ------------------------------------------------------------------ 读表
def read(work):
    """-> [{段, 口播词, 情绪, 音乐, 打算, 意见}]，没有表就是 None"""
    p = f'{work}/{NAME}'
    if not os.path.exists(p):
        return None
    s = xl().load_workbook(p, data_only=True).worksheets[0]
    R = [[('' if v is None else str(v)).strip() for v in r] for r in s.iter_rows(values_only=True)]
    top = next((i for i, r in enumerate(R) if '口播词' in r and '情绪' in r), None)
    if top is None:
        raise SystemExit(f'{NAME} 里找不到“口播词”“情绪”这一行表头，是不是删掉了？')
    col = {k: R[top].index(k) for k in COLS if k in R[top]}
    get = lambda r, k: r[col[k]] if k in col else ''
    out = []
    for r in R[top + 1:]:
        if get(r, '口播词'):
            v = re.sub(r'\s', '', get(r, '音乐'))
            out.append(dict(段=len(out) + 1, 口播词=get(r, '口播词'), 情绪=get(r, '情绪'), 音乐=v if v in LOUD else '不放' if re.match('不|没|无', v) else '正常', 打算=get(r, 'AI 打算怎么配'), 意见=get(r, '你的意见')))
    return out


def changes(rows, work):
    """用户改了哪里"""
    p = f'{work}/中间文件/脚本表_原版.json'
    if not os.path.exists(p):
        return []
    old = {listen.clean(r['口播词']): r for r in json.load(open(p, encoding='utf-8'))}
    L = []
    for r in rows:
        o = old.pop(listen.clean(r['口播词']), None)
        if o is None:
            L.append(f"第 {r['段']} 段是新的，或者口播词改过（{r['口播词'][:12]}…）：{r['情绪']}，{r['音乐']}")
        else:
            L += [f"第 {r['段']} 段 {k}：{o[k] or '空'} -> {r[k] or '空'}" for k in ('情绪', '音乐', '打算') if o[k] != r[k]]
        if r['意见']:
            L.append(f"第 {r['段']} 段 用户的意见：{r['意见']}")
    return L + [f"原来这段没了：{o['口播词'][:12]}…" for o in old.values()]


def show(work):
    rows = read(work)
    if rows is None:
        raise SystemExit(f'还没有脚本表：写好 分段.txt，再跑 table {work} --draft 分段.txt')
    sents = project(work).get('sentences', [])
    T = times(rows, sents) if sents else [None] * len(rows)
    print('段｜起–止（秒）｜情绪（思路卡）｜音乐（强度）｜口播词')
    for r, t in zip(rows, T):
        card = '、'.join(dict.fromkeys(CARD[x] for x in moods(r['情绪']) if x in CARD))
        print(f"{r['段']}｜{f'{t[0]:.2f}–{t[1]:.2f}' if t else '-'}｜" + r['情绪'] + (f'（{card}）' if card else '') + f"｜{r['音乐']}" + (f"（{LOUD[r['音乐']]}）" if LOUD[r['音乐']] else '') + f"｜{r['口播词'][:16]}…{r['口播词'][-8:]}".replace('\n', ' '))
    c = changes(rows, work)
    print('\n用户改了这些，照用户的：\n' + '\n'.join('- ' + x for x in c) if c else '\n用户没改过。')
    n = f"{work}/{NAME.replace('.xlsx', '.numbers')}"
    if os.path.exists(n) and os.path.getmtime(n) > os.path.getmtime(f'{work}/{NAME}'):
        print(f'注意：有一份更新的 {os.path.basename(n)}，这里读不了。请用户在 Numbers 里 文件 > 导出为 > Excel，盖掉原来那份；或者直接把要改的说给你')


def moods(s):
    return [x for x in re.split(r'[+＋、，,/／\s]+', s) if x]


# ------------------------------------------------------------------ 核对
def check(work, sections, sents, rng=None):
    """谱和脚本表对不对得上。sections：[段的设置]"""
    rows = read(work)
    if not rows or not sents:
        return []
    bad = []
    for r, t in zip(rows, times(rows, sents)):
        if not t or (rng and (t[0] < rng[0] - .5 or t[1] > rng[1] + .5)):
            continue
        cover = [(min(S['到'], t[1]) - max(S['从'], t[0]), S) for S in sections]
        lap, S = max(cover, key=lambda x: x[0], default=(0, None))
        who = f"脚本表第 {r['段']} 段（{t[0]:.1f}–{t[1]:.1f} 秒）"
        if r['音乐'] == '不放':
            if sum(max(0, x) for x, _ in cover) > max(1.5, .3 * (t[1] - t[0])):
                bad.append(f"{who}写着不放音乐，谱里有：{S['文件']}")
        elif sum(max(0, x) for x, _ in cover) < .5 * (t[1] - t[0]):
            bad.append(f'{who}要放音乐，谱里大半是空的')
        else:
            if moods(r['情绪']) != moods(S.get('情绪', '')):
                bad.append(f"{who}的情绪是“{r['情绪']}”，{S['文件']} 写的是“{S.get('情绪', '没写')}”。照表重写，再改谱头上的“情绪”")
            if abs(S['强度'] - LOUD[r['音乐']]) > .6:
                bad.append(f"{who}的音乐是“{r['音乐']}”，{S['文件']} 的强度该是 {LOUD[r['音乐']]}，现在是 {S['强度']:g}")
    return bad


def cuts(work, sents):
    """自带音乐：照表换段 -> ['0:3', '23.4:0', …]"""
    rows = read(work) or []
    T = times(rows, sents) if rows and sents else []
    return [f"{t[0]:g}:{LOUD[r['音乐']]}" for r, t in zip(rows, T) if t]


def main(a):
    if (a.set or a.redo) and os.path.exists(f'{a.work}/~${NAME}'):
        raise SystemExit(f'{NAME} 还在 Excel 里开着，现在改会和用户改的打架。请用户存好、关掉再来')
    if a.draft:
        d, p = project(a.work), f'{a.work}/{NAME}'
        paras = listen.script_paragraphs(a.script or d.get('script'))
        os.makedirs(f'{a.work}/中间文件', exist_ok=True)
        if os.path.exists(p):
            if not a.redo:
                raise SystemExit(f'已经有 {NAME} 了，用户可能改过。真要重出，加 --redo（旧的会留一份）')
            shutil.copy(p, f"{a.work}/中间文件/脚本表_{time.strftime('%m%d_%H%M%S')}.xlsx")
        rows = draft(a.draft, paras, d.get('sentences', []))
        write(a.work, rows, times(rows, d['sentences']) if d.get('sentences') else [None] * len(rows))
        json.dump(rows, open(f'{a.work}/中间文件/脚本表_原版.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print(f'脚本表出好了：{p}，{len(rows)} 段。打开给用户改，等用户回话。\n')
    if a.set:
        k, KEY = int(a.set[0]), {'情绪': '情绪', '音乐': '音乐', '意见': '你的意见'}
        W = xl().load_workbook(f'{a.work}/{NAME}')
        s = W.worksheets[0]
        top = next(r[0].row for r in s.iter_rows() if '口播词' in [c.value for c in r])
        head = {c.value: c.column for c in s[top]}
        body = [r for r in range(top + 1, s.max_row + 1) if s.cell(r, head['口播词']).value]
        for x in a.set[1:]:
            c, v = x.split('=', 1)
            if c not in KEY or not 1 <= k <= len(body) or (c == '音乐' and v not in LOUD):
                raise SystemExit(f'改不了 {x}：写成 --set 段号 情绪=压抑 音乐=不放（音乐只有 {"、".join(LOUD)}）')
            s.cell(body[k - 1], head[KEY[c]]).value = v
        W.save(f'{a.work}/{NAME}')
    show(a.work)
