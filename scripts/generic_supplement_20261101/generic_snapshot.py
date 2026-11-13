"""Read-only evidence snapshot for a fixed supplemental campaign."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import time


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def snapshot(run):
    state = read(run/'state.json')
    result = dict(schema=1, captured_at=time.time(), hostname=socket.gethostname(), run=str(run),
                  state=state, protocol=read(run/'protocol.json'),
                  split=read(run/'data/split.json'), verification=read(run/'data/verification.json'),
                  gates=read(run/'evidence/gates.json'), progress={})
    statistics = run/'statistics/report.md'
    if statistics.is_file():
        result['statistics_report'] = statistics.read_text()
    # Audio inventory is deliberately not embedded in every snapshot.
    if result['verification']:
        value=result['verification']
        result['verification']={k:v for k,v in value.items() if k not in ('files','inventory','audio_files')}
    if state and state.get('current'):
        folder=run/'training'/state['current']
        for name in ('progress.json','optimizer_observation.json','verified_training.json','claim.json'):
            result['progress'][name]=read(folder/name)
        result['progress']['checkpoints']=[{'path':str(p),'bytes':p.stat().st_size}
            for p in sorted(folder.glob('checkpoint_step*.pt'))]
    result['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu',
                                           '--format=csv,noheader'],text=True).strip()
    result['processes']=subprocess.run(['pgrep','-af','generic_'],text=True,capture_output=True).stdout
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('/home/linyangshi/speech_music_asr_repro/runs/generic_supplement_20261101'))
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    value=snapshot(args.run)
    if args.output:
        with args.output.open('x') as stream:
            json.dump(value,stream,indent=2,allow_nan=False)
        print(json.dumps({'output':str(args.output),'sha256':hashlib.sha256(args.output.read_bytes()).hexdigest()}))
    else:
        print(json.dumps(value,indent=2,allow_nan=False))
