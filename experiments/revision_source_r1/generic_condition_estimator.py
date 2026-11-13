"""Independent log-template estimator. No enhancer or recognizer in training."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

N = 48000
SNR = (-5, 0, 5, 10)


class TemplateEstimator(nn.Module):
    def __init__(self, mel_bands=0):
        super().__init__()
        self.mel_bands = mel_bands
        layers = []
        for a,b in zip((1,32,32,48),(32,32,48,48)):
            layers += [nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(8,b),nn.SiLU()]
        self.local = nn.Sequential(*layers)
        self.recurrent = nn.GRU(48*8+mel_bands,64,num_layers=2,batch_first=True,bidirectional=True)
        self.head = nn.Conv2d(48+128,2,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, energy, mel=None):
        center = energy.mean((1,2),keepdim=True)
        scale = energy.std((1,2),keepdim=True,unbiased=False).clamp_min(.1)
        local = self.local(((energy-center)/scale).unsqueeze(1))
        b,c,p,t = local.shape
        if p != 88:
            raise ValueError("Expected 88 template bins")
        pooled = local.reshape(b,c,8,11,t).mean(3).permute(0,3,1,2)
        context = pooled.reshape(b,t,c*8)
        if self.mel_bands:
            if mel is None or mel.shape != (b,self.mel_bands,t):
                raise ValueError("Missing aligned mel context")
            mel = ((mel-mel.mean((1,2),keepdim=True))
                   / mel.std((1,2),keepdim=True,unbiased=False).clamp_min(.1))
            context = torch.cat((context,mel.transpose(1,2)),dim=-1)
        context,_ = self.recurrent(context)
        joined = torch.cat((local,context.transpose(1,2).unsqueeze(2).expand(-1,-1,p,-1)),1)
        correction, confidence = self.head(joined).unbind(1)
        return energy + correction*scale, confidence


def spectral_power(base, wave):
    spec = base.legacy.complex_stft(wave,1024,256)
    return spec.square().sum(-1).clamp_min(1e-16)


def log_template(power, mask):
    return torch.log1p(torch.einsum("pf,bft->bpt",mask,power) / mask.sum(-1).clamp_min(1.)[None,:,None])


def mel_filter(mel_bands, device):
    from torchaudio.functional import melscale_fbanks

    return melscale_fbanks(513,0.,8000.,mel_bands,16000,norm="slaney",mel_scale="slaney").to(device)


def log_mel(power, bank):
    return torch.log1p(torch.einsum("fm,bft->bmt",bank,power))


def load_rows(ev, data):
    return {kind:ev.read_manifest(data/"manifests"/f"{kind}.jsonl")
            for kind in ("train","dev")}


def prepare(ev, base, data, dest):
    evidence = json.loads((data/"verification.json").read_text())
    if not evidence["passed"]:
        raise ValueError("Missing a passed reference inventory")
    rows = load_rows(ev,data)
    for k in rows:
        if ev.sha_file(data/"manifests"/f"{k}.jsonl") != evidence["manifests"][k]["sha256"]:
            raise ValueError(f"{k} manifest differs from the verified archive")
    all_files = {k:{item[x] for _,item,_ in v for x in ("speech_audio","music_audio")}
                 for k,v in rows.items()}
    if all_files["train"] & all_files["dev"]:
        raise ValueError("Train and Dev share source paths")
    inventory = {v["path"]:v for v in evidence["files"]}
    verified = {}
    for i,path in enumerate(sorted(all_files["train"]|all_files["dev"]),1):
        record = inventory[path]
        st = Path(path).stat()
        digest = ev.sha_file(path)
        if (st.st_size != record["expected_size_bytes"] or digest != record["expected_sha256"]):
            raise ValueError(f"Source differs from archive: {path}")
        verified[path] = digest
        if i % 2000 == 0:
            print("verified",i,flush=True)
    if {verified[p] for p in all_files["train"]} & {verified[p] for p in all_files["dev"]}:
        raise ValueError("Train and Dev share source content")
    files = {}
    for i,path in enumerate(sorted({r["music_audio"] for _,r,_ in rows["train"]}),1):
        wave = base.legacy.load_audio_mono(path,sample_rate=16000).numpy()
        if len(wave)<1 or not np.isfinite(wave).all():
            raise ValueError(f"Invalid train track: {path}")
        filename = dest/(hashlib.sha256(path.encode()).hexdigest()+".npy")
        with filename.open("xb") as file:
            np.save(file,wave,allow_pickle=False)
        files[path] = dict(path=str(filename),samples=len(wave),sha256=ev.sha_file(filename))
        if i % 50 == 0:
            print("cached train tracks",i,flush=True)
    ev.json_new(dest/"data_gate.json",dict(passed=True,hostname=socket.gethostname(),
        train_rows=len(rows["train"]),dev_rows=len(rows["dev"]),train_tracks=len(files),
        manifests={k:ev.sha_file(data/"manifests"/f"{k}.jsonl") for k in rows},
        files_verified=len(verified),reference_inventory_sha256=ev.sha_file(data/"verification.json"),
        train_music=files))


class Chunks(torch.utils.data.Dataset):
    def __init__(self, rows, music, steps, seed):
        self.rows,self.music,self.size,self.seed = rows,music,steps*12,seed

    def __len__(self):
        return self.size

    def __getitem__(self,index):
        import soundfile as sf
        _,row,_ = self.rows[index%len(self.rows)]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed,index]))
        with sf.SoundFile(row["speech_audio"]) as handle:
            if handle.samplerate != 16000 or handle.channels != 1:
                raise ValueError("Unexpected LibriSpeech training format")
            handle.seek(int(rng.integers(max(1,len(handle)-N+1))))
            speech = handle.read(N,dtype="float32")
        speech = np.pad(speech,(0,N-len(speech)))
        noise = np.load(self.music[row["music_audio"]]["path"],mmap_mode="r",allow_pickle=False)
        if len(noise)<N:
            music = np.resize(noise,N)
        else:
            start = int(rng.integers(len(noise)-N+1))
            music = noise[start:start+N]
        snr = SNR[int(rng.integers(len(SNR)))]
        scale = np.sqrt(max(1e-12,np.sum(speech**2,dtype=np.float64)) /
                        max(1e-12,np.sum(music**2,dtype=np.float64)) * 10**(-snr/10))
        return (speech+music*np.float32(scale)).astype("float32"),speech


def objective(predicted, logits, clean, wave, voiced_weight):
    error = predicted-clean
    weight = 1.
    if voiced_weight>1:
        # Speech-only lag autocorrelation, aligned to the STFT frame grid.
        frames = F.pad(wave,(320,320)).unfold(-1,640,256)
        frames = frames-frames.mean(-1,keepdim=True)
        spectrum = torch.fft.rfft(frames,n=2048).abs().square()
        ac = torch.fft.irfft(spectrum,n=2048)[...,35:248]
        p = F.pad(frames.square().cumsum(-1),(1,0))
        lags = torch.arange(35,248,device=wave.device)
        den = (p[...,640-lags]*(p[...,-1:]-p[...,lags])).clamp_min(1e-10).sqrt()
        c = ac/den
        peak = (c[...,1:-1] >= c[...,:-2]) & (c[...,1:-1] > c[...,2:]) & (c[...,1:-1] >= .65)
        voiced = peak.any(-1) & (p[...,-1] > p[...,-1].amax(-1,keepdim=True)*1e-3)
        weight = 1 + (voiced_weight-1)*((error<0)&voiced[:,None,:])
    value = (error.abs()*weight).mean()
    label = torch.exp(-error.detach().abs()/.5)
    confidence = F.binary_cross_entropy_with_logits(logits,label)
    return value+.1*confidence, value,confidence


def train(ev,base,data,cache,out,args):
    gate = json.loads((cache/"data_gate.json").read_text())
    if (not gate["passed"] or gate["hostname"] != socket.gethostname()
            or any(ev.sha_file(data/"manifests"/f"{k}.jsonl")!=d for k,d in gate["manifests"].items())):
        raise ValueError("Training requires this host's verified data")
    rows = load_rows(ev,data)["train"]
    order = np.random.default_rng(args.seed).permutation(len(rows))
    rows = [rows[i] for i in order]
    mel_bands = 80 if args.context_mel else 0
    bank = mel_filter(mel_bands,"cuda") if mel_bands else None
    bank_sha = ev.tensor_hash(bank.cpu()) if bank is not None else None
    module = TemplateEstimator(mel_bands).cuda()
    n = sum(p.numel() for p in module.parameters())
    if n>=1_000_000:
        raise ValueError("Estimator exceeds 1M parameters")
    reference = data.parent/"training"/f"seed3407_stage3_{args.arm}"/"checkpoint_step3000.pt"
    recipe = torch.load(reference,map_location="cpu",weights_only=True)["args"]
    if (recipe.get("sample_rate",16000),recipe.get("n_fft",1024),
            recipe.get("hop_length",256)) != (16000,1024,256):
        raise ValueError("Unsupported template grid")
    mask = base.factory(recipe["arch"],recipe["channels"],recipe["blocks"],sample_rate=16000,
                        n_fft=recipe.get("n_fft",1024)).pitch_mask.cuda()
    if mask.shape[0] != 88:
        raise ValueError("Expected 88 harmonic bins")
    opt = torch.optim.AdamW(module.parameters(),lr=3e-4)
    loader = torch.utils.data.DataLoader(Chunks(rows,gate["train_music"],args.steps,args.seed),batch_size=12,
                num_workers=4,pin_memory=True,multiprocessing_context="spawn")
    ev.json_new(out/"protocol.json",dict(seed=args.seed,arm=args.arm,steps=args.steps,batch=12,seconds=3,precision="fp32",
        lr=3e-4,snr=list(SNR),voiced_under_weight=args.weight,parameters=n,
        mel_bands=mel_bands,mel_filter_sha256=bank_sha,
        template_sha256=ev.tensor_hash(mask.cpu()),reference_checkpoint_sha256=ev.sha_file(reference),
        data_gate_sha256=ev.sha_file(cache/"data_gate.json"),script_sha256=ev.sha_file(__file__),
        gpu=torch.cuda.get_device_name(0)))
    start = time.monotonic()
    initial = ev.state_hash(module.state_dict())
    torch.cuda.reset_peak_memory_stats()
    for step,(mix,speech) in enumerate(loader,1):
        mix,speech = mix.cuda(non_blocking=True),speech.cuda(non_blocking=True)
        power = spectral_power(base,mix)
        x,y = log_template(power,mask),log_template(spectral_power(base,speech),mask)
        mel = log_mel(power,bank) if bank is not None else None
        if step==1:
            with torch.no_grad():
                a,b = module(x,mel),module(x,mel)
                for left,right in zip(a,b,strict=True):
                    torch.testing.assert_close(left,right,atol=0,rtol=0)
        prediction,confidence = module(x,mel)
        loss,value,aux = objective(prediction,confidence,y,speech,args.weight)
        if not bool(loss.isfinite()):
            raise ValueError(f"Nonfinite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(module.parameters(),5,error_if_nonfinite=True)
        opt.step()
        if step==1:
            updated = ev.state_hash(module.state_dict())
            if updated == initial:
                raise ValueError("First optimizer step did not change parameters")
            ev.json_new(out/"first_update.json",dict(initial=initial,updated=updated,loss=float(loss.detach())))
        if step==1 or step%100==0 or step==args.steps:
            print(dict(step=step,loss=float(loss.detach()),log_l1=float(value.detach()),
                       confidence_bce=float(aux.detach()),elapsed=time.monotonic()-start,
                       peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20),flush=True)
        if step%1000==0 or step==args.steps:
            path = out/f"checkpoint_step{step}.pt"
            tmp = path.with_suffix(".partial")
            torch.save(dict(model=module.state_dict(),optimizer=opt.state_dict(),step=step,
                            arm=args.arm,template_sha256=ev.tensor_hash(mask.cpu()),
                            mel_bands=mel_bands,mel_filter_sha256=bank_sha,
                            weight=args.weight,sha256=ev.state_hash(module.state_dict())),tmp)
            tmp.rename(path)
    ev.json_new(out/"training_summary.json",dict(steps=step,elapsed_seconds=time.monotonic()-start,
                final_checkpoint_sha256=ev.sha_file(path),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","train"))
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--steps",type=int,default=20000)
    parser.add_argument("--seed",type=int,default=3407)
    parser.add_argument("--weight",type=float,choices=(1.,2.),default=1.)
    parser.add_argument("--arm",choices=("harmonic_fc","ordinary_fc","shuffled_fc"),default="harmonic_fc")
    parser.add_argument("--context-mel",action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    sys.path.insert(0,str(args.root/"scripts/generic_supplement_20261101"))
    import generic_evaluate as ev
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    base = ev.runtime(args.root/"scripts/generic_frozen_20261027")
    data = args.root/"runs/generic_supplement_20261101/data"
    if args.mode=="prepare":
        prepare(ev,base,data,ev.claim_output(args.cache))
    else:
        if not args.out or args.steps < 1:
            parser.error("train requires --out and positive --steps")
        train(ev,base,data,args.cache,ev.claim_output(args.out),args)


if __name__=="__main__":
    main()
