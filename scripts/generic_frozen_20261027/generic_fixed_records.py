"""Keep a latest fixed-model table above the append-only experiment history."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo
from generic_coincidence_records import atomic_text, render_html

START = "<!-- generic-fixed-20261025:start -->"
END = "<!-- generic-fixed-20261025:end -->"


def render(snapshot):
    summary, state = snapshot["summary"], snapshot["state"]
    lines = ["## 固定旧谐波主方法：匹配置乱对照与独立Test",
             "核验时间：" + snapshot["captured_at"] + "；状态：" + state["status"] + "。",
             "主方法固定为旧phase_aligned_harmonic_mid（Dev20.0721%），普通对照固定为同轮ordinary_mid（Dev20.5393%）。"
             "不加入新一致性、门控或白化模块，不重新挑选旧模型。新置乱组只改变原谐波掩码的频率拓扑；等覆盖频点内固定置乱，保留每模板支持数和逐频覆盖量，能量池化及提取/投影模板一致。",
             "同一个stage1 6000步父模型；seed3407、独立3000步、AdamW重置、lr3e-5、batch12、3秒、FP32、118146参数。"
             "先补置乱组并锁定3000步终点，再用冻结识别器评价三组Test。Dev2163条，Test2096条；均为-5/0/5/10dB。无论Dev是否获胜，三组都按协议做Test；不根据Test换模型或继续搜索。",
             "### 固定模型对比表", "| 方法 | Dev WER % | Test WER % | Test SI-SNRi dB | Test错误词/参考词 |",
             "| --- | --- | --- | --- | --- |"]
    for row in summary["results"]:
        dev, test, quality = row.get("dev"), row.get("test"), row.get("quality")
        d = f"{dev['overall']['wer_pct']:.4f}" if dev else "待完成"
        t = f"{test['overall']['wer_pct']:.4f}" if test else "待完成"
        q = f"{quality['overall_si_snri']:.4f}" if quality else "待完成"
        counts = f"{test['overall']['errors']}/{test['overall']['words']}" if test else "待完成"
        lines.append(f"| {row['variant']} | {d} | {t} | {q} | {counts} |")
    lines += ["", "### 拓扑消融配对表", "| Split与对照 | 主方法-对照 pp | 相对WER降低 % | 配对错误词差 |",
              "| --- | --- | --- | --- |"]
    for name, value in summary["comparisons"].items():
        lines.append(f"| {name} | {value['candidate_minus_reference_pp']:+.4f} | {value['relative_wer_reduction_pct']:+.3f} | {value['paired_error_difference']:+d} |")
    for row in summary["results"]:
        for split in ("dev", "test"):
            if not row.get(split):
                continue
            lines += ["", "### " + row["variant"] + " " + split + " 分SNR",
                      "| SNR dB | WER % | 错误词/参考词 | S/D/I | SI-SNRi dB |", "| --- | --- | --- | --- | --- |"]
            for snr in ("-5", "0", "5", "10"):
                g = row[split]["by_snr"][snr]
                q = row.get("quality") if split == "test" else None
                si = f"{q['by_snr_si_snri'][snr]:.4f}" if q else "待完成" if split == "test" else "本轮未测"
                lines.append(f"| {snr} | {g['wer_pct']:.4f} | {g['errors']}/{g['words']} | {g['substitutions']}/{g['deletions']}/{g['insertions']} | {si} |")
    lines += ["", "### 运行证据"]
    for job in state["jobs"]:
        lines.append(f"{job['tag']}：{job['status']}；阶段={job.get('phase', '待运行')}；错误={job.get('error', '无')}。")
    run = snapshot["runs"]["shuffled"]
    p, first = run["progress"], run["first_log"]
    lines.append(f"正式训练步数={p.get('step', -1)+1}/3000；loss={p.get('loss')}；累计秒={p.get('elapsed_seconds')}；峰值MiB={p.get('peak_allocated_mib')}；首步参数变化={first.get('first_parameter_max_update')}；正式checkpoint={run['checkpoints']}。")
    for name, gate in snapshot["gates"].items():
        lines.append(f"{name}门禁：passed={gate.get('passed', '未完成')}。")
    lines += ["主模型及普通模型文件指纹在protocol.json预先冻结；三模型最终指纹在model_lock.json冻结后才开放Test。",
              "源码SHA256：" + snapshot["protocol"]["source_bundle_sha256"],
              "本轮仅一个训练种子；Test可检验该固定模型的泛化，不代表训练随机性检验。该Test在历史实验中曾使用，本轮是选型后冻结复评，不声称从未接触的全新盲测集。"
              "保留历史普通对比度19.9474%等有利/不利结果，它们属于不同配置，不用来替换当前匹配对照。不给定谐波必胜结论，按真实配对结果判断。",
              "结束条件：置乱训练/Dev核验及三组Test WER、SI-SNRi/逐条核验完成；失败阻断下游，不自动加实验、不做多seed、不恢复定时。"]
    return "\n\n".join(lines[:4]) + "\n\n" + "\n".join(lines[4:]) + "\n"


def publish_records(snapshot, destination, *, server=False):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    body = render(snapshot)
    event = {"summary": snapshot["summary"], "runs": snapshot["runs"],
             "jobs": [{k: j.get(k) for k in ("tag", "status", "phase", "error")} for j in snapshot["state"]["jobs"]],
             "gates": {k: g.get("passed") for k, g in snapshot["gates"].items()}, "state": snapshot["state"]["status"]}
    event_id = hashlib.sha256(json.dumps(event, sort_keys=True).encode()).hexdigest()
    marker = "<!-- generic-fixed-event:" + event_id + " -->"
    stamp = "<!-- generic-fixed-at:" + snapshot["captured_at"] + " -->"
    date = datetime.fromisoformat(snapshot["captured_at"]).astimezone(ZoneInfo("Asia/Shanghai")).date().isoformat()
    daily = destination / (date + (".md" if server else "_实验日报.md"))
    old = daily.read_text() if daily.exists() else "# " + date + " 实验日报\n"
    if marker not in old:
        atomic_text(daily, old + "\n\n" + marker + "\n" + stamp + "\n" + body)
    if not server:
        for suffix in (".md", ".html"):
            path = destination / ("背景音乐语音识别方法实验" + suffix)
            old = path.read_text()
            if any(datetime.fromisoformat(v) > datetime.fromisoformat(snapshot["captured_at"])
                   for v in re.findall(r"<!-- generic-fixed-at:(.*?) -->", old)):
                raise ValueError("Refusing stale snapshot")
            value = render_html(body) if suffix == ".html" else body
            block = START + "\n" + stamp + "\n" + value + END
            if START in old:
                if old.count(START) != 1 or old.count(END) != 1:
                    raise ValueError("Ambiguous report section")
                result = old[:old.index(START)] + block + old[old.index(END)+len(END):]
            elif suffix == ".html":
                match = re.search(r"<body[^>]*>", old)
                if not match:
                    raise ValueError("HTML body missing")
                result = old[:match.end()] + "\n" + block + "\n" + old[match.end():]
            else:
                first, rest = old.split("\n", 1)
                result = first + "\n\n" + block + "\n\n" + rest
            atomic_text(path, result)
    return {"daily": str(daily), "sha256": hashlib.sha256(daily.read_bytes()).hexdigest()}
