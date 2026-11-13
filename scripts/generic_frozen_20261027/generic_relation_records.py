"""Finite-campaign reporting; preserve every unrelated report section."""
from datetime import datetime
import hashlib
import html
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo


START = "<!-- generic-relation-20261025:start -->"
END = "<!-- generic-relation-20261025:end -->"


def atomic_text(path, text):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def render(snapshot):
    protocol, state, summary = [snapshot[key] for key in ("protocol", "state", "summary")]
    assert protocol["seed"] == 3407 and len(protocol["variants"]) == 4
    assert summary["test_evaluated"] is False
    lines = ["## 保留谐波阶次的关系建模四组实验", "核验时间：" + snapshot["captured_at"],
             "状态：" + state["status"] + "。这是有限训练队列；不恢复定时器，不增加seed或额外搜索。",
             "固定协议：seed3407，同一个stage1 6000步父checkpoint，独立训练各3000步；lr3e-5、batch12、3秒、FP32、118308参数，数据顺序/损失/冻结识别器不变。仅固定终点的全量Dev2163条（-5/0/5/10dB），不评价Test。",
             "依据：原中层谐波20.0721%优于匹配普通20.5393%；谱对比度谐波20.2671%却差于普通19.9474%；再加持续性仍为谐波20.2513%、普通19.9837%。这些不利结果全部保留。本轮回到未白化的功率谱，不沿用谱对比度、持续性或归因损失。",
             "假设：原模板把六阶谐波先合并成频带总能量，丢失了各阶次能量关系。本轮保留88模板×6阶，使用共享6→12→6关系MLP（162参数）产生0.5至1.5权重，再注入中层FiLM；初始化权重为1，可回到原总能量。四组为ordinary_relation（普通三角频带内六个连续子带）、harmonic_relation（真实六阶谐波）、shuffled_relation（在相同覆盖量的频点内固定置乱，保留频率覆盖）、collapsed_relation（只向MLP输入重复的总平均能量，保留原阶次聚合能量）。四组总参数完全相同，推理只读mixture。",
             "| 组别 | 状态 | 步数 | Dev WER % | 错误词数/参考词数 | S/D/I |",
             "| --- | --- | --- | --- | --- | --- |"]
    for row in summary["results"]:
        p = snapshot["runs"].get(row["tag"], {}).get("progress", {})
        count = str(p["step"] + 1) + "/3000" if "step" in p else "尚未正式开训"
        dev = row.get("dev")
        verified = row.get("verified")
        metric = f"{dev['wer_pct']:.4f}" if dev else "待完成"
        errors = f"{dev['overall']['enhanced']['errors']}/{dev['overall']['enhanced']['words']}" if dev else "未取得"
        sdi = "/".join(str(verified["overall"][k]) for k in ("substitutions", "deletions", "insertions")) if verified else "待CSV核验"
        lines.append(f"| {row['variant']} | {row['status']} | {count} | {metric} | {errors} | {sdi} |")
    lines += ["", "### 配对比较", "| 对比 | 候选-对照 pp（负值更好） | 相对WER降低 % | 配对错误词差 |", "| --- | --- | --- | --- |"]
    for name, value in summary.get("comparisons", {}).items():
        lines.append(f"| {name} | {value['candidate_minus_reference_pp']:+.4f} | {value['relative_wer_reduction_pct']:+.3f} | {value['paired_error_difference']:+d} |")
    if not summary.get("comparisons"):
        lines.append("| 尚无已核验成对结果 | 待完成 | 待完成 | 待完成 |")
    for row in summary["results"]:
        if row.get("verified"):
            lines += ["", "### " + row["variant"] + " 分SNR", "| SNR dB | WER % | 错误词/参考词 | S/D/I |", "| --- | --- | --- | --- |"]
            for snr in ("-5", "0", "5", "10"):
                g = row["verified"]["by_snr"][snr]
                lines.append(f"| {snr} | {g['wer_pct']:.4f} | {g['errors']}/{g['words']} | {g['substitutions']}/{g['deletions']}/{g['insertions']} |")
    lines += ["", "### 实际运行证据"]
    for tag, run in snapshot["runs"].items():
        p, first = run.get("progress", {}), run.get("first_log", {})
        lines.append(f"{tag}：步数={p.get('step', -1)+1}，loss={p.get('loss')}，累计秒={p.get('elapsed_seconds')}，峰值MiB={p.get('peak_allocated_mib')}，首步参数变化={first.get('first_parameter_max_update')}，正式checkpoint={run.get('checkpoints', [])}。")
        lines.append(f"关系分支首层/输出层累计变化：{p.get('relation_first_max_change')}/{p.get('relation_output_max_change')}；对应梯度范数：{p.get('relation_first_gradient_norm')}/{p.get('relation_output_gradient_norm')}。")
    for key, value in snapshot.get("gates", {}).items():
        lines.append(f"{key}：passed={value.get('passed', '未完成')}。")
    lines += ["冻结源码SHA256：" + protocol["source_bundle_sha256"],
              "停止条件：四组训练和Dev/CSV核验结束即停止；若出现数值、门禁、显存或GPU冲突错误，保留证据并阻断下游。成功标准：谐波同时优于普通、置乱和合并阶次对照，且超过旧谐波20.0721%。匹配ordinary改善0.10pp仅为工程参考，不是显著性标准；若失败则据实记录，不强行宣称有效。",
              "创新边界：已有PHASEN等研究建模谐波相关性；本轮研究的是面向背景音乐识别的阶次保留和关系条件化，不声称首次使用谐波。单seed Dev搜索不能替代独立Test验证，也不能排除语音自身谐波的作用。参考：https://arxiv.org/abs/1911.04697；https://www.dafx14.uni-erlangen.de/papers/dafx14_alessio_degani_a_pitch_salience_function.pdf。",
              "模板局限：1024点FFT下，原谐波模板仅44/88音高有完整六阶，第4音高模板为空。该离散化保持不变，各组支持统计保存mask_support.json；参数相同不代表有效输入容量相同，须综合普通与拓扑对照解释。",
              "历史有利/不利结果保留在以下原章节。当前轮次未测SI-SNRi和Test，不以旧值代替。"]
    body = "\n\n".join(lines[:6]) + "\n\n" + "\n".join(lines[6:]) + "\n"
    return body


def replace(old, block, html_mode=False):
    if START in old:
        if old.count(START) != 1 or old.count(END) != 1:
            raise ValueError("Ambiguous managed block")
        return old[:old.index(START)] + block + old[old.index(END)+len(END):]
    if html_mode:
        match = re.search(r"<body[^>]*>", old)
        if not match:
            raise ValueError("Missing HTML body")
        return old[:match.end()] + "\n" + block + "\n" + old[match.end():]
    first, rest = old.split("\n", 1)
    return first + "\n\n" + block + "\n\n" + rest


def render_html(body):
    output, table_open = [], False
    for line in body.splitlines():
        if line.startswith("|"):
            cells = [v.strip() for v in line.strip("|").split("|")]
            if all(re.fullmatch(r"[-: ]+", v) for v in cells):
                continue
            tag = "td" if table_open else "th"
            if not table_open:
                output.append("<table>")
                table_open = True
            output.append("<tr>" + "".join("<" + tag + ">" + html.escape(v) + "</" + tag + ">" for v in cells) + "</tr>")
        else:
            if table_open:
                output.append("</table>")
                table_open = False
            if line:
                level = 3 if line.startswith("### ") else 2 if line.startswith("## ") else 0
                output.append(f"<h{level}>" + html.escape(line[level+1:]) + f"</h{level}>" if level else "<p>" + html.escape(line) + "</p>")
    if table_open:
        output.append("</table>")
    return "<section>" + "\n".join(output) + "</section>"


def publish_records(snapshot, destination, *, server=False):
    destination = Path(destination)
    body = render(snapshot)
    if not server:
        for suffix in (".md", ".html"):
            path = destination / ("背景音乐语音识别方法实验" + suffix)
            previous = re.findall(r"<!-- generic-relation-at:(.*?) -->", path.read_text())
            if any(datetime.fromisoformat(v) > datetime.fromisoformat(snapshot["captured_at"]) for v in previous):
                raise ValueError("Refusing stale report snapshot")
    event = {"state": snapshot["state"]["status"], "jobs": [
        {k: j.get(k) for k in ("tag", "status", "phase", "error")} for j in snapshot["state"]["jobs"]],
        "summary": snapshot["summary"], "runs": snapshot["runs"], "gates": snapshot.get("gates", {})}
    event["summary"] = {k: v for k, v in event["summary"].items() if k != "updated_at"}
    event_id = hashlib.sha256(json.dumps(event, sort_keys=True).encode()).hexdigest()
    marker = "<!-- generic-relation-event:" + event_id + " -->"
    stamp = "<!-- generic-relation-at:" + snapshot["captured_at"] + " -->"
    date = datetime.fromisoformat(snapshot["captured_at"]).astimezone(ZoneInfo("Asia/Shanghai")).date().isoformat()
    destination.mkdir(parents=True, exist_ok=True)
    daily = destination / (date + (".md" if server else "_实验日报.md"))
    old = daily.read_text() if daily.exists() else "# " + date + " 实验日报\n"
    if marker not in old:
        atomic_text(daily, old + "\n\n" + marker + "\n" + stamp + "\n" + body)
    if not server:
        for suffix in (".md", ".html"):
            path = destination / ("背景音乐语音识别方法实验" + suffix)
            old = path.read_text()
            previous = re.findall(r"<!-- generic-relation-at:(.*?) -->", old)
            if any(datetime.fromisoformat(v) > datetime.fromisoformat(snapshot["captured_at"]) for v in previous):
                raise ValueError("Refusing stale report snapshot")
            value = render_html(body) if suffix == ".html" else body
            atomic_text(path, replace(old, START + "\n" + stamp + "\n" + value + END, suffix == ".html"))
    return {"daily": str(daily), "sha256": hashlib.sha256(daily.read_bytes()).hexdigest(), "event_id": event_id}
