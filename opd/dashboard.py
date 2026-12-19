"""Offline, standalone Chinese HTML and SVG. No fonts, scripts or chart libraries to install."""
from html import escape
from math import isfinite
from statistics import median

from .progress import write_text

COLORS = ("#00766d", "#4753b1", "#b44b15", "#8f4c91")
FONT = "Segoe UI,Microsoft YaHei,PingFang SC,sans-serif"


def number(v, percent=False):
    if v is None:
        return "—"
    return f"{100*v:.1f}%" if percent else f"{v:.4g}"


def chart(title, steps, series, percent=False):
    """Use real update numbers as x coordinates and break a line at a missing observation."""
    values = [v for _, ys in series for v in ys if v is not None]
    if not all(map(isfinite, values)):
        raise ValueError("Invalid chart value")
    lo, hi = (0, 1) if percent else (min([0, *values]), max([0, *values]))
    if hi == lo:
        hi = lo+1
    x = lambda i: 318 if len(steps) == 1 else 86+474*(i-steps[0])/(steps[-1]-steps[0])
    y = lambda v: 238-152*(v-lo)/(hi-lo)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 596 282" width="596" height="282" '
           f'font-family="{FONT}" font-size="14" fill="#47566b" role="img" aria-label="{escape(title)}">',
           '<rect width="596" height="282" fill="white" rx="10"/>',
           f'<text x="22" y="30" font-weight="700" fill="#162d40" font-size="19">{escape(title)}</text>',
           '<text x="570" y="29" text-anchor="end">横轴 · 更新步</text>']
    for j in range(5):
        tick = lo + (hi-lo)*j/4
        svg += [f'<path d="M86 {y(tick):.1f}H560" stroke="#e0e7ed"/>',
                f'<text x="76" y="{y(tick)+5:.1f}" text-anchor="end">{number(tick, percent)}</text>']
    if lo < 0 < hi:
        svg.append(f'<path d="M86 {y(0):.1f}H560" stroke="#a7b6c6" stroke-dasharray="5 3"/>')
    ticks = steps if len(steps) <= 7 else [steps[round(i*(len(steps)-1)/5)] for i in range(6)]
    for i in ticks:
        svg.append(f'<text x="{x(i):.1f}" y="262" text-anchor="middle">{i}</text>')
    for index, (label, vals) in enumerate(series):
        color = COLORS[index]
        left = 24+index*int(552/len(series))
        svg += [f'<circle cx="{left}" cy="56" r="5" fill="{color}"/>',
                f'<text x="{left+12}" y="61" fill="{color}">{escape(label)}　{number(vals[-1], percent)}</text>']
        last = None
        for i, v in zip(steps, vals, strict=True):
            if v is None:
                last = None
                continue
            px, py = x(i), y(v)
            if last:
                svg.append(f'<path d="M{last[0]:.2f} {last[1]:.2f}L{px:.2f} {py:.2f}" '
                           f'stroke="{color}" stroke-width="2.5"/>')
            svg.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.8" fill="{color}" stroke="white">'
                       f'<title>第 {i} 步 · {escape(label)} {number(v, percent)}</title></circle>')
            last = px, py
    if not values:
        svg.append('<text x="320" y="154" text-anchor="middle">暂无适用记录</text>')
    return "".join(svg)+"</svg>"


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f2f5f7;color:#142e45;font:16px/1.65 'Segoe UI','Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1250px;margin:auto;padding:26px 24px 60px}
header{background:#103549;color:white;border-radius:14px;padding:24px 30px;border-left:6px solid #2ab9a6}
header p{color:#dceff0;margin:4px 0}header b{color:#8ae1ce;letter-spacing:1px;font-size:14px}
h1{font-size:28px;margin:4px 0}h2{font-size:22px;margin:26px 0 8px}
p{margin:8px 0 14px;color:#41546a}nav{display:flex;flex-wrap:wrap;gap:8px 22px;margin-top:12px}
a{color:#006f65;text-decoration:none;font-weight:600}a:hover{text-decoration:underline}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:13px;margin-top:14px}
svg{width:100%;height:auto;display:block;border:1px solid #dce6ea;border-radius:11px;break-inside:avoid}
.table{overflow-x:auto;border-radius:10px;background:white;border:1px solid #dce6ea}
table{border-collapse:collapse;text-align:right;width:100%;white-space:nowrap}
td,th{padding:10px 13px;border-bottom:1px solid #e8eef2}th{font-size:14px;background:#e4eef1;color:#3a5365}
td:first-child,th:first-child{text-align:left;font-weight:600}tr:last-child td{border:0}
.primary{background:#e3f7ef;color:#00564e;font-weight:bold}tr:hover td{background:#ecf5f8}
aside{padding:12px 18px;border-radius:8px;background:#fff4d9;color:#704415;margin-top:16px}
@media(max-width:820px){.grid{grid-template-columns:1fr}main{padding:14px 10px}header{padding:16px}h1{font-size:23px}body{font-size:15px}td,th{padding:9px}}
@media screen and (max-width:720px){
  .table{border:none;background:none}table,tbody{display:block}thead{display:none}
  tr{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));border:1px solid #dce6ea;border-radius:10px;margin-bottom:10px;background:white}
  td,td:first-child{text-align:left;padding:5px 12px;border:0;white-space:normal}
  td::before{content:attr(data-heading);display:block;font-size:12px;color:#496273}
  td:first-child{grid-column:1/-1;border-bottom:1px solid #dce6ea}
  td:first-child::before{display:inline;margin-right:8px}
}
@media print{body{background:white}main{padding:0}.table{overflow:visible}td,th{font-size:10px;padding:5px}nav{display:none}h2{break-after:avoid}.grid{grid-template-columns:1fr 1fr}}
"""


def table(headings, rows):
    head = "".join(f"<th>{escape(s)}</th>" for s in headings)
    body = []
    for cells in rows:
        style = ' class="primary"' if cells[0] == "TEST" else ""
        body.append(f"<tr{style}>"+"".join(
            f'<td data-heading="{escape(k)}">{escape(str(v))}</td>'
            for k,v in zip(headings, cells, strict=True))+"</tr>")
    return f'<div class="table"><table><thead><tr>{head}</tr></thead><tbody>'+"".join(body)+"</tbody></table></div>"


def comparisons(pairs):
    rows = []
    for key, name in (("test", "TEST"), ("dev", "DEV"), ("train", "TRAIN"), ("all_faults", "全部故障题")):
        if key not in pairs:
            continue
        s = pairs[key]
        n = s["runs"]
        a, b = s["before_after"]["correct"]
        rows.append([name, s["cases"], f"{a}/{n} · {a/n:.1%}", f"{b}/{n} · {b/n:.1%}",
                     f"{(b-a)/n*100:+.2f}", s["fixed"], s["lost"],
                     " → ".join(map(str, s["no_valid_submission"]))])
    if not rows:
        return "<p>等待完整的训练前后配对评测。</p>"
    return table(["集合", "独立题", "原始 9B", "更新后", "变化（百分点）", "改对", "改错", "无效提交"], rows)


def trends(stats):
    if len(stats) < 6:
        return "<p>满 6 步后显示首尾两个互不重叠窗口的中位数。</p>"
    rows = []
    for window in (stats[:3], stats[-3:]):
        row = [f'第 {window[0]["step"]}–{window[-1]["step"]} 步']
        for key in ("mean_abs_gap", "active_fraction", "grad_norm", "update_l2", "max_replay_error"):
            row.append(number(median(s[key] for s in window), key == "active_fraction"))
        rows.append(row)
    return table(["窗口中位数", "平均 |A|", "|A| ≥ 0.1", "梯度范数", "参数变化 L2", "最大回放偏差"], rows)


def render(out, stats, result):
    figures = out/"figures"
    figures.mkdir(exist_ok=True)
    points = result["validation"]
    step = result["step"]
    state = ("完整验收" if result["complete"] else
             "模型已冻结 · 验收中" if result["frozen"] else "训练过程记录")
    content = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
               '<meta name="viewport" content="width=device-width, initial-scale=1">',
               '<title>CUJBench | 9B 蒸馏与独立评测</title>', '<style>'+STYLE+'</style><main>',
               f'<header><b>CUJBENCH　 /　 PURE OPD　　 {state}</b><h1>27B → 9B　训练信号与诊断表现</h1>',
               f'<p>更新 {step} / 26 步　·　训练 {result["processed"]} / 51 题　·　原始 P0　·　非思考　·　每轮至多一次工具调用</p></header>',
               '<nav><a href="#pairs">前后对照</a><a href="#dev">验证集</a><a href="#training">训练信号</a><a href="#actions">动作分段</a></nav>']
    if result["pending_steps"]:
        pending = "、".join(map(str, result["pending_steps"]))
        content.append(f'<aside>第 {pending} 步的验证尚不完整。当前只显示完整节点。</aside>')
    last = points[-1]["step"]
    label = f"第 0 步与第 {last} 步" if last else "已记录原始 9B"
    content += [f'<h2 id="pairs">01　根因分类命中 · {label}</h2>',
                comparisons(result["paired"]),
                '<p>主结论看 TEST，全部故障题含 51 道 TRAIN。每题贪心评测两遍，改对与改错按同题同遍统计。有效提交且组件和类型都正确才计命中。</p>']
    if "test" not in result["paired"]:
        content.append('<aside>尚无完整 TEST 配对结果，不能用 DEV 推断最终泛化成绩。</aside>')
    elif not result["complete"]:
        content.append('<aside>TEST 已完成。等待 TRAIN 独立评测，不汇总不完整的故障题。</aside>')

    def add(name, title, source, lines, percent=False):
        series = [(label, [get(r) for r in source]) for label, get in lines]
        image = chart(title, [r["step"] for r in source], series, percent)
        write_text(figures/(name+".svg"), image)
        content.append(image)

    content.append('<h2 id="dev">02　DEV 与健康对照</h2>')
    rows = []
    for point in points:
        d, h = point["dev"], point["healthy"]
        rows.append([point["step"], point["processed"], f'{d["correct"]}/{d["runs"]}',
                     "、".join(map(str, d["by_repeat"])), d["disagreement"],
                     f'{number(d["recall_mean"], True)} ({d["recall_n"]})',
                     f'{h["correct"]}/{h["runs"]}', h["valid_but_not_healthy"], h["no_valid_submission"]])
    content += [table(["步数", "训练题", "DEV 命中", "两遍各命中", "两遍不一致题数", "证据召回（有效数）",
                       "健康通过", "误报", "未有效提交"], rows),
                '<p>DEV 共 17 题。健康题 2 道单列。证据召回按有效提交取平均，另列未提交记零的全体均值。图例数字是最后一个已完成节点的值。</p>',
                '<div class="grid">']
    for k, title in [("correct", "DEV · 根因分类正确率"), ("component", "DEV · 组件正确率"),
                     ("kind", "DEV · 类型正确率"), ("submitted", "DEV · 有效提交率")]:
        add("dev_"+k, title, points, [("占比", lambda p: p["dev"][k]/p["dev"]["runs"])], True)
    add("dev_recall", "DEV · 证据编号召回率", points,
        [("有效提交", lambda p: p["dev"]["recall_mean"]), ("全体", lambda p: p["dev"]["recall_all"])], True)
    add("healthy", "健康题 · 明确提交无故障", points,
        [("通过率", lambda p: p["healthy"]["correct"]/p["healthy"]["runs"])], True)
    content += ['</div><h2 id="training">03　每次更新的学习信号</h2>',
                '<p>每一步使用新题与新采样。A 是教师与采样时学生对同一生成 token 的自然对数概率差。阈值只作描述。请结合梯度、实际更新量和 DEV 变化判断，不能单凭一条曲线认定收敛或信号消失。</p>']
    if stats:
        content.append(trends(stats))
        content.append('<div class="grid">')
        for key, title in [("sampled_objective", "采样优化目标 · 可为负值"),
                           ("mean_abs_gap", "平均 |A| · 自然对数单位"),
                           ("grad_norm", "梯度 L2 范数 · 裁剪前"),
                           ("update_l2", "LoRA 参数变化 · L2 范数"),
                           ("target_tokens", "参与更新的生成 token 数")]:
            add(key, title, stats, [("末步", lambda row: row[key])])
        add("active_fraction", "不同 |A| 阈值下的 token 占比", stats,
            [("≥ 0.01", lambda r: r["fraction_ge_0_01"]), ("≥ 0.1", lambda r: r["active_fraction"]),
             ("≥ 1", lambda r: r["fraction_ge_1"])], True)
        content.append('</div><h2 id="actions">04　按输出内容分段</h2>')
        content.append('<p>文本可包含说明或总结，不能视为隐藏思维。工具与提交含 XML 格式。没有该类 token 的步骤留空。下表按全部已采样 token 加权。</p>')
        rows = []
        for key, name in (("text", "文本"), ("tool", "调查工具"), ("submit", "诊断提交"), ("stop", "独立停止符")):
            sections = [r["sections"][key] for r in stats if r["sections"][key]["tokens"]]
            n = sum(s["tokens"] for s in sections)
            pos, neg = (sum(s[k] for s in sections) for k in ("positive", "negative"))
            gap = sum(s["tokens"]*s["mean_abs_gap"] for s in sections)
            rows.append([name, n, len(sections), number(gap/n if n else None), pos, neg,
                         number((pos+neg)/n if n else None, True)])
        content.append(table(["输出部分", "token 数", "出现步数", "平均 |A|", "A ≥ 0.1", "A ≤ −0.1", "|A| ≥ 0.1 占比"], rows))
        content.append('<div class="grid">')
        for metric, title in [("mean_abs_gap", "分段平均 |A|"), ("active_fraction", "分段 |A| ≥ 0.1 的占比")]:
            add("segments_"+metric, title, stats,
                [(label, lambda r, k=k: r["sections"][k][metric])
                 for k, label in (("text", "文本"), ("tool", "工具"), ("submit", "提交"))],
                metric == "active_fraction")
        content.append("</div>")
    else:
        content.append('<p id="actions">等待第一次有效更新。</p>')
    content.append("</main></html>")
    write_text(out/"overview.html", "\n".join(content))
