"""Explicitly authorized diagnostic insertion, without the old template-SNR gate."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import generic_condition_estimator as estimate
import generic_condition_followup as follow
import generic_condition_study as study
import generic_diagnostics as diag
from generic_condition_repair import feature_pair

ACTIVE_THRESHOLD = .1


def signed_error(torch, energy, clean):
    active = clean > ACTIVE_THRESHOLD
    error = (energy-clean).double()
    result = {}
    for label, selected in (("active",active),("inactive",~active)):
        values = error[selected]
        result[label] = dict(cells=values.numel(),
            under_sum=float((-values).clamp_min(0).sum()),
            over_sum=float(values.clamp_min(0).sum()),
            squared_sum=float(values.square().sum()))
    return result


def error_summary(rows, kind):
    result = {}
    for label in ("active","inactive"):
        sums = {key:sum(r["signed"][kind][label][key] for r in rows)
                for key in ("cells","under_sum","over_sum","squared_sum")}
        result[label] = dict(**sums,under_l1=sums["under_sum"]/max(1,sums["cells"]),
            over_l1=sums["over_sum"]/max(1,sums["cells"]))
    return result


def decision(effect, diagnostic_only):
    improvement = -effect["wer_delta_pp"]
    ci = effect["wer_delta_ci95_track"]
    if ci is None:
        return dict(improvement_pp=improvement,rule="insufficient_clusters",automatic_stage3=False,
                    diagnostic_only=diagnostic_only)
    # Inspect interval schema rather than accidentally reversing the gain sign.
    if isinstance(ci,dict):
        endpoints = ci.get("ci95",ci.get("interval"))
        if endpoints is None:
            raise ValueError(f"Unknown bootstrap interval schema: {ci}")
    else:
        endpoints = ci
    excludes_zero = max(endpoints)<0
    verdict = ("eligible_stage3" if improvement>=.5 and excludes_zero else
               "best_variant_probe_only" if .2<=improvement<.5 else "return_to_diagnostics")
    return dict(improvement_pp=improvement,delta_ci_excludes_zero=excludes_zero,
                rule=verdict,diagnostic_only=diagnostic_only,
                automatic_stage3=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("root","assets","checkpoint","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    ap.add_argument("--anchors",action="store_true")
    ap.add_argument("--old-diagnostic",action="store_true")
    ap.add_argument("--limit",type=int,default=0)
    args = ap.parse_args()
    if args.limit and (args.limit>16 or args.limit<0 or "smoke" not in args.out.name):
        ap.error("Limited runs require a smoke output")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    sys.path.insert(0,str(args.root/"scripts/generic_supplement_20261101"))
    import generic_evaluate as ev
    import torch
    import torchaudio
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    dest = ev.claim_output(args.out)
    trained = torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    full = trained.get("architecture")=="full_v3"
    if full:
        protocol_file = args.checkpoint.parent/"protocol.json"
        if ev.sha_file(protocol_file)!=trained.get("protocol_sha256"):
            raise ValueError("Training protocol does not match the checkpoint")
        protocol = json.loads(protocol_file.read_text())
        if (trained.get("seed")!=3407 or protocol.get("seed")!=3407
                or protocol.get("architecture")!="full_v3"
                or trained.get("variant")!=protocol.get("variant")
                or trained.get("arm")!=protocol.get("arm")
                or trained.get("smoke")!=protocol.get("smoke")
                or trained.get("step")!=protocol.get("steps")):
            raise ValueError("Checkpoint metadata differs from the fixed training protocol")
        if not args.limit and (trained.get("smoke") is not False or trained.get("step")!=20000):
            raise ValueError("Formal evaluation requires a non-smoke 20000-step checkpoint")
    if not full and not args.old_diagnostic:
        raise ValueError("Old checkpoints require explicit --old-diagnostic authorization")
    mel_bands = trained.get("mel_bands",0)
    bank = estimate.mel_filter(mel_bands,"cuda") if mel_bands else None
    if bank is not None and ev.tensor_hash(bank.cpu())!=trained["mel_filter_sha256"]:
        raise ValueError("Mel filter differs from training")
    run = args.root/"runs/generic_supplement_20261101"
    manifest = run/"data/manifests/dev.jsonl"
    entries = ev.read_manifest(manifest)
    if len(entries)!=2703:
        raise ValueError("Expected the full frozen 2703-item development manifest")
    archived,prev = follow.archived(ev,run,manifest,entries,3407,trained["arm"])
    if args.limit:
        indices = [i for k in ("-5","0","5","10")
                   for i in [j for j,e in enumerate(entries) if e[-1]==k][:args.limit]]
        entries,archived = ([r[i] for i in sorted(indices)] for r in (entries,archived))
    base = ev.runtime(args.root/"scripts/generic_frozen_20261027")
    reference = run/"training"/f"seed3407_stage3_{trained['arm']}"/"checkpoint_step3000.pt"
    frontend = ev.Frontend(SimpleNamespace(front_end="checkpoint",checkpoint=reference),base,torch,None,None)
    model,mask = frontend.model,frontend.model.pitch_mask
    if (frontend.details["checkpoint_sha256"]!=prev["frontend"]["checkpoint_sha256"]
            or ev.tensor_hash(mask.cpu())!=trained["template_sha256"]):
        raise ValueError("Incorrect frozen front end or template coordinates")
    if full:
        from generic_condition_estimator_v3 import FullEstimator
        predictor = FullEstimator(trained["variant"],mask.detach().cpu()).cuda().eval().requires_grad_(False)
    else:
        predictor = estimate.TemplateEstimator(mel_bands).cuda().eval().requires_grad_(False)
    predictor.load_state_dict(trained["model"],strict=True)
    if trained["sha256"]!=ev.state_hash(predictor.state_dict()):
        raise ValueError("Predictor checkpoint state mismatch")
    raw = args.root/"data/raw"
    files = diag.verify_files(ev,entries,archived,raw,raw)
    recognizer,bundle,pin = ev.load_official("base",args.assets/"pins",torch,torchaudio)
    recognizer.cuda()
    if pin["loaded_state_sha256"]!=prev["recognizer"]["loaded_state_sha256"]:
        raise ValueError("Frozen recognizer mismatch")
    protocol = dict(version="20261107_wer_revision",seed=3407,split="dev",smoke=bool(args.limit),
        anchors=args.anchors,old_diagnostic=args.old_diagnostic,
        template_gate_override="User explicitly authorizes diagnostic insertion despite failed template-SNR gate",
        active_cell_rule="clean log1p template energy > 0.1; fixed before signed-error analysis",
        stage3_rule="normal WER reduction >=0.5 pp and music-cluster CI excludes0; 0.2-0.5 best variant probe only",
        auto_stage3=False,test_used=False,source_script_sha256=ev.sha_file(__file__),
        checkpoint_sha256=ev.sha_file(args.checkpoint),manifest_sha256=ev.sha_file(manifest),
        frozen_frontend=frontend.details,recognizer=pin,
        bounded_oracle="min(clean spectral power,mix spectral power) through fixed template operator; clipping diagnostic, not information bound",
        unbounded_oracle="algebraic clean identity; not evidence of input sufficiency or compression bottleneck")
    ev.json_new(dest/"protocol.json",protocol)
    modes = ["normal","predictor"]+(["speech_only","film_off","bounded_oracle"] if args.anchors else [])
    rows = []
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), (dest/"items.jsonl").open("x") as stream:
        for entry,ref in zip(entries,archived,strict=True):
            pair = study.source_pair(base,entry,files)
            if (ev.tensor_hash(pair.speech),ev.tensor_hash(pair.mixture))!=(ref["speech_sha256"],ref["mixture_sha256"]):
                raise ValueError("Development waveform mismatch")
            mix,speech = pair.mixture.cuda(),pair.speech.cuda()
            spec = base.legacy.complex_stft(mix,frontend.n_fft,frontend.hop)
            power = spec.square().sum(-1).clamp_min(1e-16)[None]
            cleanpower = estimate.spectral_power(base,speech[None])
            energy = model.harmonic_features(power.sqrt())[0]
            clean = model.harmonic_features(cleanpower.sqrt())[0]
            first = frontend(mix)
            firstpower = estimate.spectral_power(base,first[None])
            firstenergy = model.harmonic_features(firstpower.sqrt())[0]
            if full:
                output,confidence = predictor(power.sqrt(),energy,firstenergy if trained["variant"]=="corr" else None)
            else:
                mel = estimate.log_mel(power,bank) if bank is not None else None
                output,confidence = predictor(energy,mel)
                output = output.clamp_min(0)
            if not bool(torch.isfinite(output).all()):
                raise ValueError("Nonfinite predicted condition")
            if not rows:
                if full:
                    again = predictor(power.sqrt(),energy,firstenergy if trained["variant"]=="corr" else None)[0]
                else:
                    again = predictor(energy,mel)[0].clamp_min(0)
                torch.testing.assert_close(output,again,atol=0,rtol=0)
                torch.testing.assert_close(feature_pair(torch,energy,mask)[1],model.harmonic_features(power.sqrt())[1],atol=1e-5,rtol=1e-5)
            bounded = estimate.log_template(torch.minimum(power,cleanpower),mask)
            conditions = dict(predictor=output)
            if args.anchors:
                conditions.update(speech_only=clean,bounded_oracle=bounded)
            energies = dict(input=energy,first=firstenergy,estimator=output,bounded=bounded)
            row = dict(id=ref["id"],music=entry[1]["music_audio"],snr_db=entry[-1],
                clean_energy=float(clean.double().square().sum()),
                errors={k:float((v-clean).double().square().sum()) for k,v in energies.items()},
                signed={k:signed_error(torch,v,clean) for k,v in energies.items()},
                confidence=float(confidence.sigmoid().mean()),
                ratio_gt_one_cells=int((cleanpower>power).sum()),spectral_cells=power.numel(),
                clipped_clean_power=float((cleanpower-power).clamp_min(0).double().sum()),
                total_clean_power=float(cleanpower.double().sum()))
            simix = float(base.legacy.si_snr(mix[None],speech[None])[0])
            def decode(wave):
                return follow.decode(torch,ev,base,recognizer,bundle.get_labels(),wave,speech,simix,ref["ref"],entry[-1])
            row["normal"] = decode(first)
            if row["normal"]["hyp"]!=ref["hyp"]:
                ev.json_new(dest/"failure.json",dict(id=ref["id"],archived=ref["hyp"],actual=row["normal"]["hyp"]))
                raise ValueError("Frozen normal transcript mismatch; not relaxing equality")
            for key,value in conditions.items():
                with patch.object(model,"harmonic_features",return_value=feature_pair(torch,value,mask)):
                    wave = frontend(mix)
                row[key] = decode(wave)
            if args.anchors:
                wave,_ = diag.enhance(torch,frontend,spec,None,"film_off",mix.numel())
                row["film_off"] = decode(wave)
            rows.append(row)
            stream.write(json.dumps(row,allow_nan=False)+"\n")
            if len(rows)%100==0 or len(rows)==len(entries):
                stream.flush()
                print(dict(items=len(rows),total=len(entries),seconds=time.monotonic()-start),flush=True)
    groups = {}
    for key in ("all","-5","0","5","10"):
        selected = [r for r in rows if key in ("all",r["snr_db"])]
        truth = sum(r["clean_energy"] for r in selected)
        groups[key] = dict(n=len(selected),
            metrics={m:ev.aggregate([r[m] for r in selected])["overall"] for m in modes},
            effects={m:study.gain(selected,m,"normal") for m in modes[1:]},
            template_snr_db={k:10*math.log10(max(truth,1e-12)/max(1e-12,sum(r["errors"][k] for r in selected))) for k in energies},
            signed={k:error_summary(selected,k) for k in energies},
            oracle_ratio_gt_one_fraction=sum(r["ratio_gt_one_cells"] for r in selected)/sum(r["spectral_cells"] for r in selected),
            oracle_clipped_clean_power_fraction=sum(r["clipped_clean_power"] for r in selected)/sum(r["total_clean_power"] for r in selected))
    ev.json_new(dest/"summary.json",dict(groups=groups,smoke=bool(args.limit),
        checkpoint_sha256=protocol["checkpoint_sha256"],protocol_sha256=ev.sha_file(dest/"protocol.json"),
        items_sha256=ev.sha_file(dest/"items.jsonl"),decision=decision(groups["all"]["effects"]["predictor"],args.old_diagnostic),
        elapsed_seconds=time.monotonic()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
