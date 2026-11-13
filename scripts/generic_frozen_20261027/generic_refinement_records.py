"""Finite-campaign reporting; preserve every unrelated report section."""
from datetime import datetime
import hashlib
import html
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo


START = "<!-- generic-refinement-20261024:start -->"
END = "<!-- generic-refinement-20261024:end -->"


def atomic_text(path, text):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def render(snapshot):
    protocol, state, summary = [snapshot[key] for key in ("protocol", "state", "summary")]
    assert protocol["seed"] == 3407 and len(protocol["variants"]) == 4
    assert summary["test_evaluated"] is False
    lines = ["## 中层谱对比度与持续性四组优化", "核验时间：" + snapshot["captured_at"],
             "状态：" + state["status"] + "。这是有限训练队列；不恢复定时器，不增加seed或额外搜索。",
             "固定协议：seed3407，同一个stage1 6000步父checkpoint，独立训练各3000步；lr3e-5、batch12、3秒、FP32、118146参数，数据顺序/损失/冻结识别器不变。仅固定终点的全量Dev2163条（-5/0/5/10dB），不评价Test。",
             "依据：前四组中层谐波20.0721%优于匹配普通20.5393%；音乐归因谐波20.3601%虽优于普通20.5279%，但没有超过无归因的谐波，因此不沿用归因监督。新四组固定中层注入：普通/谐波 × 谱对比度/谱对比度加持续性。",
             "谱对比度：功率除以31个频点的局部均值谱包络，并设每帧全频均值0.001倍的地板及20倍上限；保留原88个固定模板。持续性：9帧约144ms均值与当前能量的一致度加权，权重限于0.5至1。两条路线的普通/谐波处理完全一致，不新增参数或损失，推理只读mixture。",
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
    for key, value in snapshot.get("gates", {}).items():
        lines.append(f"{key}：passed={value.get('passed', '未完成')}。")
    lines += ["冻结源码SHA256：" + protocol["source_bundle_sha256"],
              "停止条件：四组训练和Dev/CSV核验结束即停止；若出现数值、门禁、显存或GPU冲突错误，保留证据并阻断下游。谐波相对匹配ordinary改善0.10pp为后续投入的工程参考线，不是显著性标准，也不预设一定有效。",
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
            previous = re.findall(r"<!-- generic-refinement-at:(.*?) -->", path.read_text())
            if any(datetime.fromisoformat(v) > datetime.fromisoformat(snapshot["captured_at"]) for v in previous):
                raise ValueError("Refusing stale report snapshot")
    event = {"state": snapshot["state"]["status"], "jobs": [
        {k: j.get(k) for k in ("tag", "status", "phase", "error")} for j in snapshot["state"]["jobs"]],
        "summary": snapshot["summary"], "runs": snapshot["runs"], "gates": snapshot.get("gates", {})}
    event["summary"] = {k: v for k, v in event["summary"].items() if k != "updated_at"}
    event_id = hashlib.sha256(json.dumps(event, sort_keys=True).encode()).hexdigest()
    marker = "<!-- generic-refinement-event:" + event_id + " -->"
    stamp = "<!-- generic-refinement-at:" + snapshot["captured_at"] + " -->"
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
            previous = re.findall(r"<!-- generic-refinement-at:(.*?) -->", old)
            if any(datetime.fromisoformat(v) > datetime.fromisoformat(snapshot["captured_at"]) for v in previous):
                raise ValueError("Refusing stale report snapshot")
            value = render_html(body) if suffix == ".html" else body
            atomic_text(path, replace(old, START + "\n" + stamp + "\n" + value + END, suffix == ".html"))
    return {"daily": str(daily), "sha256": hashlib.sha256(daily.read_bytes()).hexdigest(), "event_id": event_id}
