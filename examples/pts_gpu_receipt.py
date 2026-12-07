"""Reduce completed card-local observations; sign the scientific receipt with a fresh one-use key."""
import argparse
import base64
import csv
from decimal import Decimal as D
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

SRC=Path(__file__).resolve().parent
OUT=SRC.parent/'results/direct-pts-pilot/gpu'


def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()


def table(filename,rows):
    with (OUT/filename).open('x') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('fixtures',type=Path);args=p.parse_args()
    cap=json.loads((OUT/'admission.json').read_bytes());assert sha(args.fixtures)==cap['payload_sha256']['fixtures.zip']
    with ZipFile(args.fixtures) as z: meta=json.loads(z.read('metadata.json'))
    deviceinfo={};raw=[];summary=[];checks={};upper=D(0)
    for name in ('L40S','H100'):
        log=[json.loads(line) for line in (OUT/(name+'.jsonl')).read_text().splitlines()]
        dev,qual,*timings,last=log
        assert (dev['kind'],qual['kind'],last['kind'])==('device','qualified','complete')
        deviceinfo[name]=dev; checks[name]=qual
        life=json.loads((OUT/(name+'-lifecycle.json')).read_bytes());assert life['status']=='complete' and life['exec_code']==0
        upper+=D(str(life['client_lifecycle_seconds']))*D(cap['all_in_price_usd_per_hour'][name])/3600
        for (beta,r),group in itertools.groupby(timings,key=lambda x:(x['beta'],x['r'])):
            vals=list(group);assert all(x['kind']=='timing' for x in vals)
            peak=max(x['kernel_card_aps'] for x in vals); best=max(vals,key=lambda x:x['kernel_card_aps'])
            batches=[x['batch'] for x in vals];assert batches[:7]==[1,32,128,256,512,1024,2048]
            # Distinguish finite-width operating point from sustained plateau.
            k=next(i for i,x in enumerate(vals) if x['kernel_card_aps']>=.9*peak)
            plateau=next((x['batch'] for i,x in enumerate(vals[:-2]) if min(a['kernel_card_aps'] for a in vals[i:])>=.9*peak),None)
            full=next(x for x in vals if x['batch']==2048)
            summary.append(dict(device=name,beta=beta,R=r,N_cav=full['n'],fixture=full['fixture'],
                first_batch_at_90pct_of_observed_peak=batches[k],confirmed_plateau_batch=plateau,
                largest_tested_batch=batches[-1],last_doubling_gain_percent=100*(vals[-1]['kernel_card_aps']/vals[-2]['kernel_card_aps']-1),
                peak_kernel_card_attempts_per_s=peak,peak_kernel_batch=best['batch'],
                batch2048_kernel_card_attempts_per_s=full['kernel_card_aps'],batch2048_e2e_card_attempts_per_s=full['e2e_card_aps']))
            for x in vals:
                raw.append(dict(device=name,beta=beta,R=r,N_cav=x['n'],batch=x['batch'],fixture=x['fixture'],
                    attempts_per_s=x['kernel_card_aps'],per_chain_attempts_per_s=x['kernel_chain_aps'],
                    e2e_attempts_per_s=x['e2e_card_aps'],per_chain_e2e_attempts_per_s=x['e2e_chain_aps'],
                    acceptance_fraction=x['acceptance_fraction'],attempts_per_repetition=x['attempts_per_rep'],repetitions=3))
    assert len(summary)==56
    table('throughput.csv',raw);table('saturation.csv',summary)
    sources=[*SRC.glob('pts_gpu_*.py'),SRC/'pts_gpu_kernel.cu']
    payload=[OUT/f for f in ('admission.json','L40S.jsonl','H100.jsonl','L40S-lifecycle.json','H100-lifecycle.json','throughput.csv','saturation.csv')]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);key=tmp/'ephemeral.key';sig=tmp/'sig';pub=OUT/'receipt-public.pem';receipt=OUT/'receipt.json'
        def ssl(*args):subprocess.run(['openssl',*map(str,args)],check=True)
        ssl('genpkey','-algorithm','ED25519','-out',key)
        ssl('pkey','-in',key,'-pubout','-out',pub)
        record=dict(study=cap['study'],scope='GPU microbenchmark only; no new reference samples, no physical dynamics output or campaign.',
            software='sm_89 and sm_90 native cubins; nvcc 12.8.93, -O3 -std=c++17 -arch=sm_XX -cubin; Python stdlib CUDA driver API.',
            input_packet_sha256=meta['source_sha256'],hardware=deviceinfo,qualification=checks,
            law='NH H=sum over occupied sites of (occupied NN count minus ideal)^2; ideal A=3,B=5. Independent uniform draws on the periodic Euclidean ball with replacement (native Lemire and counter stream, same site/type = no-op). Positive delta uses U64 < floor(2^64 exp(-beta delta)) with decimal beta. Exterior species frozen. All affected frozen energy terms included via full-torus initialized counts on the first shell.',
            warm_fixture='8 admitted reference parents x 2 fixed centers x 2 starts = 32 templates at each beta and R, cycled for timing only. Immutable initial states restored for each repetition; independent chain and repetition keys. Batch 1 uses only the first unpermuted template; batch >=32 balanced. No cold reference used.',
            cold_fixture='3.20/3.40 synthetic cost controls only: a shuffled fixed-composition 20^3 array, two centers/both starts. NOT aged, equilibrated, or measured cold reference overlap physics.',
            oracle='Independent Python/NumPy full 8000-site energy recomputation before/after every proposed exchange. 100-decimal-digit floor thresholds. Both cards required to match (site a,b, integer delta, accepted) for every step and final type/count bytes on all interior/halo sites, before any timing. 4 chains x 96 attempts x 28 cases = 10,752 attempts per card.',
            protocol='One warmup per case, then 3 repetitions of 256 attempted exchanges per chain per width, reset fixture each time, 3 independent proposal seeds. Acceptance counts unlike moves actually accepted; all no-ops counted in attempted work. Estimates cover these fixtures/acceptance regimes, not late-time acceptance on independent cold physical states.',
            rate_definitions='attempts_per_s = batch*256 / median CUDA-event kernel elapsed seconds. e2e_attempts_per_s = same numerator / median host wall seconds (H2D states, launch/sync, D2H full state and accepted counts). Per-chain rates divide these observed card rates by the actual batch width. Setup/driver load/allocations/fixture packing/analysis/durable storage not in timing; hardware lifecycle is separate. E2E pays full state transfers every 256 attempts; this frequency is a conservative costing scenario, not the physical checkpoint schedule.',
            saturation_definition='First measured width reaching 90% of the maximum measured whole-device kernel rate. A stronger plateau is reported only if all subsequent widths (at least two additional widths) remain >=90%. Blank = plateau not certified, NOT saturation at the final width. Last-doubling gains given; no extrapolation above width 32768. The 2048-chain full campaign cell has its own exact measured throughput.',
            price_usd_per_gpu_hour_including_declared_host=cap['all_in_price_usd_per_hour'],maximum_usd_admitted=cap['aggregate_usd_max'],
            observed_client_lifecycle_compute_usd_at_declared_rates=str(upper),
            costing_note='Client request-to-termination durations multiplied by declared resource rates, not provider invoice. Outbound network blocked. Up to 16 MiB aggregate egress was reserved at full price. Workspace-wide billing not queried; no unrelated account data. Exit 137 is the explicit teardown of sleep after successful measurement exec (exit 0).',
            hashes_sha256={f.name:sha(f) for f in [*sources,*payload,pub]},
            attestation='Self-signed benchmark artifact (ephemeral Ed25519 public key); verifies integrity, not a provider signature or identity. Verify: base64 -d receipt.sig.b64 > /tmp/pts.sig; openssl pkeyutl -verify -pubin -inkey receipt-public.pem -rawin -in receipt.json -sigfile /tmp/pts.sig')
        with receipt.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
        ssl('pkeyutl','-sign','-inkey',key,'-rawin','-in',receipt,'-out',sig)
        with (OUT/'receipt.sig.b64').open('x') as f:f.write(base64.b64encode(sig.read_bytes()).decode()+'\n')
        ssl('pkeyutl','-verify','-pubin','-inkey',pub,'-rawin','-in',receipt,'-sigfile',sig)


if __name__=='__main__':main()
