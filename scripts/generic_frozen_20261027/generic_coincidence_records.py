"""Finite-campaign reporting; preserve every unrelated report section."""
from datetime import datetime
import hashlib
import html
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo


START = "<!-- generic-coincidence-20261025:start -->"
END = "<!-- generic-coincidence-20261025:end -->"


def atomic_text(path, text):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def render(snapshot):
    protocol, state, summary = [snapshot[key] for key in ("protocol", "state", "summary")]
    assert protocol["seed"] == 3407 and len(protocol["variants"]) == 4
    assert summary["test_evaluated"] is False
    lines = ["## 显式跨阶一致性四组实验", "核验时间：" + snapshot["captured_at"],
             "状态：" + state["status"] + "。这是有限训练队列；不恢复定时器，不增加seed或额外搜索。",
             "固定协议：seed3407，同一个stage1 6000步父checkpoint，独立训练各3000步；lr3e-5、batch12、3秒、FP32、118146参数，数据顺序/损失/冻结识别器不变。仅固定终点的全量Dev2163条（-5/0/5/10dB），不评价Test。",
             "依据：旧中层谐波20.0721%；上一轮关系MLP谐波20.0744%、普通20.5438%、置乱20.5415%、合并阶次20.0789%。关系MLP比合并对照只少2个错误词，比旧谐波多1个错误词，不能证明额外MLP有效。普通对比度19.9474%仍更低；保留全部有利/不利历史结果。",
             "假设：显式跨阶共同出现比自由MLP更适合这个小模型。对六阶的有效支持带取RMS幅度a，c=GM(a+epsilon)/(AM(a)+epsilon)，epsilon=0.01*AM(a)+1e-6；原功率池化乘(0.5+0.5*c)后log1p。空/单阶模板旁路，低能量但有结构支持的阶次不能排除。无额外可训练参数，不加入白化、持续性或额外损失。四组：ordinary_coincidence普通连续子带、harmonic_coincidence真实谐波、shuffled_coincidence覆盖保持的频率拓扑置乱、arithmetic_coincidence原中层谐波池化且关闭新特征。均118146参数，推理仅读mixture。",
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
        lines.append(f"FiLM增益/偏置/音高投影累计参数变化：{p.get('harmonic_gain_max_change')}/{p.get('harmonic_bias_max_change')}/{p.get('pitch_projection_max_change')}；对应梯度：{p.get('harmonic_gain_gradient_norm')}/{p.get('harmonic_bias_gradient_norm')}/{p.get('pitch_projection_gradient_norm')}。")
        lines.append(f"跨阶一致性c范围：{p.get('coincidence_min')}至{p.get('coincidence_max')}；按有效阶数分组均值：{p.get('coincidence_mean_by_valid_orders')}。这是能量平衡特征，不是音乐分类概率。")
    for key, value in snapshot.get("gates", {}).items():
        lines.append(f"{key}：passed={value.get('passed', '未完成')}。")
    lines += ["冻结源码SHA256：" + protocol["source_bundle_sha256"],
              "停止条件：四组训练和Dev/CSV核验结束即停止；若出现数值、门禁、显存或GPU冲突错误，保留证据并阻断下游。目标：谐波同时优于匹配普通、置乱和关闭一致性对照；相对普通和关闭特征对照降低0.10pp仅为工程目标，不是显著性标准。未超过关闭特征对照和旧谐波20.0721%时，不把这项改动称为优化成功。",
              "创新边界：谐波乘积谱和几何平均是既有方法，不把数学算子本身声称为创新。研究假设是任务相关的一致性条件化幅相增强。宽带噪声也可能具有高一致性，语音自身也有谐波，天然高阶衰减和缺失基频会影响该值；单seed Dev搜索不能排除这些因素或替代独立Test。参考：https://musicweb.ucsd.edu/~trsmyth/analysis/Harmonic_Product_Spectrum.html。",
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
            previous = re.findall(r"<!-- generic-coincidence-at:(.*?) -->", path.read_text())
            if any(datetime.fromisoformat(v) > datetime.fromisoformat(snapshot["captured_at"]) for v in previous):
                raise ValueError("Refusing stale report snapshot")
    event = {"state": snapshot["state"]["status"], "jobs": [
        {k: j.get(k) for k in ("tag", "status", "phase", "error")} for j in snapshot["state"]["jobs"]],
        "summary": snapshot["summary"], "runs": snapshot["runs"], "gates": snapshot.get("gates", {})}
    event["summary"] = {k: v for k, v in event["summary"].items() if k != "updated_at"}
    event_id = hashlib.sha256(json.dumps(event, sort_keys=True).encode()).hexdigest()
    marker = "<!-- generic-coincidence-event:" + event_id + " -->"
    stamp = "<!-- generic-coincidence-at:" + snapshot["captured_at"] + " -->"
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
            previous = re.findall(r"<!-- generic-coincidence-at:(.*?) -->", old)
            if any(datetime.fromisoformat(v) > datetime.fromisoformat(snapshot["captured_at"]) for v in previous):
                raise ValueError("Refusing stale report snapshot")
            value = render_html(body) if suffix == ".html" else body
            atomic_text(path, replace(old, START + "\n" + stamp + "\n" + value + END, suffix == ".html"))
    return {"daily": str(daily), "sha256": hashlib.sha256(daily.read_bytes()).hexdigest(), "event_id": event_id}
