"""Publish observed supplemental progress, preserving all historical report text."""
import argparse
from datetime import datetime, timezone, timedelta
import html
import json
from pathlib import Path
import re

START='<!-- SUPPLEMENT_20261101_START -->'
END='<!-- SUPPLEMENT_20261101_END -->'
ARMS=('harmonic_fc','ordinary_fc','shuffled_fc','none_no_fc','none_fc','harmonic_no_fc')
LABELS=('谐波 + FC','普通频带 + FC','打乱谐波 + FC','无分支、无 FC','无分支 + FC','谐波、无 FC')


def content(snapshot):
    state=snapshot.get('state') or {}
    protocol=snapshot.get('protocol') or {}
    stamp=datetime.fromtimestamp(snapshot['captured_at'],timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
    lines=['## 最新补实验：未见音乐与等预算析因（2026-11-01）','',
           '更新：'+stamp+'（北京时间）。状态：`'+state.get('status','未取得状态')+'`。',
           '', '### 当前对比结果', '',
           '本表只收录新音乐隔离划分上的实测结果。旧共享音乐三种子结果保留在原报告，不填入本表。', '',
           '| 模型 | 已完成种子 | 新 Dev/Test 指标 |', '| --- | --- | --- |']
    evaluations=state.get('evaluations',{})
    for arm,label in zip(ARMS,LABELS):
        values=[]
        for seed in protocol.get('seeds',[]):
            dev=evaluations.get('new_seed'+str(seed)+'_'+arm+'_dev',{})
            test=evaluations.get('new_seed'+str(seed)+'_'+arm+'_test',{})
            if dev.get('status')=='complete' and test.get('status')=='complete':
                values.append(str(seed)+': Dev '+metric(dev['summary'])+' / Test '+metric(test['summary']))
        lines.append('| '+label+' | '+str(len(values))+'/5 | '+('<br>'.join(values) if values else '尚无完成评价')+' |')
    lines += ['', '### 因子消融状态', '',
              '| 条件分支 | 无 FC、总12000步 | 有 FC、总12000步 |',
              '| --- | --- | --- |',
              '| 无 | '+finished(evaluations,'none_no_fc')+' | '+finished(evaluations,'none_fc')+' |',
              '| 谐波 | '+finished(evaluations,'harmonic_no_fc')+' | '+finished(evaluations,'harmonic_fc')+' |',
              '', '已完成并通过核验的主训练任务：'+str(len(state.get('jobs',{})))+'/55。',
              '当前任务：`'+str(state.get('current'))+'`。',
              'GPU 实测：`'+snapshot.get('gpu','未取得')+'`。']
    lines += ['', '### 当前清单外部对比', '',
              '| 系统 | Dev WER | Test WER | 训练来源 |',
              '| --- | --- | --- | --- |']
    for tag,label,origin in (('mixed','Mixed','无增强'),('clean','Clean','干净语音参考'),
                             ('hdemucs','HDemucs vocals','官方预训练，非同预算'),
                             ('comparison','Conv-TasNet','本轮scratch12000步，seed3407')):
        values=[]
        for split in ('dev','test'):
            result=evaluations.get('new_'+tag+'_'+split,{})
            values.append(metric(result['summary']) if result.get('status')=='complete' else '待完成')
        lines.append('| '+' | '.join([label,*values,origin])+' |')
    supplemental = [(tag,value) for tag,value in evaluations.items()
                    if value.get('status')=='complete' and not tag.startswith('new_seed')
                    and tag not in {'new_'+name+'_'+split for name in ('mixed','clean','hdemucs','comparison')
                                    for split in ('dev','test')}]
    if supplemental:
        lines += ['', '### 独立后端、干净语音与效率实测', '',
                  'old_ 为旧共享音乐协议，不与 new_ 未见音乐协议混算。', '',
                  '| 实验标识 | 实测结果 |', '| --- | --- |']
        for tag,value in supplemental:
            summary=value['summary']
            detail = metric(summary) if summary.get('mode')=='evaluation' else json.dumps(summary,ensure_ascii=False)
            lines.append('| `'+tag+'` | '+detail.replace('|','\\|')+' |')
    if snapshot.get('statistics_report'):
        lines += ['', snapshot['statistics_report']]
    progress=snapshot.get('progress',{}).get('progress.json')
    observation=snapshot.get('progress',{}).get('optimizer_observation.json')
    if progress:
        lines += ['正式进度：'+str(progress['step']+1)+'/'+str(progress['steps_total'])+
                  ' 步；loss='+str(progress['loss'])+'；已测峰值显存 '+str(progress.get('peak_allocated_mib'))+' MiB。']
    if observation:
        lines += ['优化器观测：'+json.dumps(observation,ensure_ascii=False)+'。']
    lines += ['', '### 执行边界', '',
              '- 新音乐池目标462/99/99，文件与内容哈希隔离；SNR独立分配为-5/0/5/10 dB。',
              '- 五个种子3407、2026、42、1234、5678；每个端点12000步、batch12、3秒、FP32。',
              '- 新训练数据必须重新通过全音频校验，CPU/GPU重复性门禁通过后才正式开训。',
              '- 独立后端为Wav2Vec2-large、HuBERT-large；旧检查点重评和新音乐划分分开记录。',
              '- 新清单Mixed/Clean/HDemucs，以及干净语音损伤、效率实测接续运行。',
              '- 租用机无原Conv-TasNet权重，gn1连接超时；安排新的12000步scratch基线，不冒充旧30000步结果。',
              '- Conv-TasNet的batch12容量预检OOM已保留；正式使用micro-batch2×累积6，有效batch12、12000次更新不变。',
              '- 所有端点固定最后一步，不按Test选型；五种子未齐不报告五种子均值或显著性。',
              '- 没有恢复定时任务；服务器为一次性后台队列。',
              '']
    failures={k:v for k,v in evaluations.items() if v.get('status')=='failed'}
    if state.get('failure') or state.get('comparison_failure') or failures:
        lines += ['### 保留的异常', '', '```text',
                  str(state.get('failure') or state.get('comparison_failure') or failures),'```','']
    return '\n'.join(lines)


def metric(summary):
    # Keep the exact schema visible if an evaluator changes rather than guessing units.
    for key in ('overall','corpus','metrics'):
        value=summary.get(key,{})
        if isinstance(value,dict):
            for name in ('wer_percent','corpus_wer_percent','wer_pct'):
                if name in value:
                    return format(value[name],'.4f')+'%'
    for key in ('wer_percent','corpus_wer_percent','wer_pct'):
        if key in summary:
            return format(summary[key],'.4f')+'%'
    return json.dumps(summary,ensure_ascii=False,separators=(',',':'))


def finished(evaluations,arm):
    n=sum(evaluations.get('new_seed'+str(seed)+'_'+arm+'_test',{}).get('status')=='complete'
          for seed in (3407,2026,42,1234,5678))
    return str(n)+'/5 个Test评价完成'


def publish(snapshot,destination):
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    text=content(snapshot)
    main=destination/'背景音乐语音识别方法实验.md'
    previous=main.read_text() if main.is_file() else '# 背景音乐语音识别方法实验\n'
    section=START+'\n'+text+'\n'+END
    if START in previous:
        if END not in previous:
            raise RuntimeError('Incomplete report marker')
        updated=re.sub(re.escape(START)+r'[\s\S]*?'+re.escape(END),lambda _:section,previous,count=1)
    else:
        head,separator,tail=previous.partition('\n')
        updated=head+'\n\n'+section+'\n'+tail
    main.write_text(updated)
    daily=destination/'2026-11-01_实验日报.md'
    history=daily.read_text() if daily.exists() else '# 2026-11-01 实验日报\n'
    daily.write_text(history+'\n'+text+'\n')
    for path in (main,daily):
        path.with_suffix('.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8">'
            '<title>'+html.escape(path.stem)+'</title><style>body{max-width:1100px;margin:32px auto;'
            'font:16px/1.65 system-ui;padding:0 20px}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>'
            '<pre>'+html.escape(path.read_text())+'</pre></html>')
    return {'main':str(main),'daily':str(daily)}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',type=Path,required=True)
    parser.add_argument('--destination',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(publish(json.loads(args.snapshot.read_text()),args.destination),ensure_ascii=False))
