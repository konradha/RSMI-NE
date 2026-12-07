"""Reduce completed measured GPU results; no remote imports, costs or launches."""
import base64
import csv
from decimal import Decimal as D
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zlib
import numpy as np

SRC=Path(__file__).resolve().parent
OUT=SRC.parent/'results/direct-pts-audit/gpu'

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def main():
    admission=json.loads((OUT/'admission.json').read_text());life=json.loads((OUT/'lifecycle.json').read_text());assert life['status']=='complete' and life['exec_code']==0
    rows=[json.loads(line) for line in (OUT/'L40S.jsonl').read_text().splitlines()];assert rows[0]['kind']=='device' and rows[1]['kind']=='qualified' and rows[-1]['kind']=='complete'
    kinds={k:[a for a in rows if a['kind']==k] for k in set(a['kind'] for a in rows)}
    assert len(kinds['timing'])==len(kinds['checkpoint'])==14 and len(kinds['cadence'])==2 and len(kinds['replay'])==len(kinds['long_chain'])==1
    table=[]
    for t,cp in zip(kinds['timing'],kinds['checkpoint']):
        assert (cp['r'],cp['beta'])==(t['r'],t['beta']) and 1<=t['r']<=7 and t['b'] in (8,9)
        n=t['n'];width=t['batch'];work=t['sweeps']*n;assert t['completed_attempt_histogram']=={str(work):width} and t['attempts']==work*width
        active=np.frombuffer(zlib.decompress(base64.b64decode(t['active_ns_u64le_zlib_b64'])),dtype='<u8');assert len(active)==width==2048 and active.min()>0
        rates=work/(active.astype(float)*1.e-9);q=np.quantile(rates,[0,.05,.5,.95,1]);wall=t['resident_wall_seconds']
        assert abs(sum(v[2] for v in t['chunks_start_end_cuda_seconds_host_seconds'])-t['kernel_seconds'])<1e-8
        table.append(dict(b=t['b'],R=t['r'],n=n,width=width,sweeps=t['sweeps'],completed_each_chain=work,completed_card=t['attempts'],accepted_card=t['accepted'],
              cuda_seconds=t['kernel_seconds'],resident_wall_seconds=wall,cuda_card_aps=t['attempts']/t['kernel_seconds'],resident_card_aps=t['attempts']/wall,
              actual_common_wall_chain_aps=work/wall,active_block_chain_aps_min=q[0],active_block_chain_aps_p05=q[1],active_block_chain_aps_median=q[2],
              active_block_chain_aps_p95=q[3],active_block_chain_aps_max=q[4],durable_partial_bytes=cp['bytes'],forced_durable_write_seconds=cp['durable_write_seconds'],
              read_restore_seconds=cp['read_seconds'],checkpoint_sweep=cp['sweep']))
    with (OUT/'resident.csv').open('x') as out:
        w=csv.DictWriter(out,fieldnames=table[0],lineterminator='\n');w.writeheader();w.writerows(table)
    files=[*SRC.glob('pts_audit_gpu*.py'),SRC/'pts_audit_gpu.cu',OUT/'resident.csv',OUT/'admission.json',OUT/'lifecycle.json',OUT/'L40S.jsonl']
    stress=OUT/'late-layout-stress.json';late=json.loads(stress.read_text()) if stress.exists() else None
    if late:assert late['sandbox']==life['sandbox'];files.append(stress)
    long=kinds['long_chain'][0];replay=kinds['replay'][0];cad=kinds['cadence'];assert long['matched'] and long['completed_attempts']==851_400_000 and replay['matched']
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);key=tmp/'key';pub=OUT/'receipt-public.pem';sig=tmp/'sig';receipt=OUT/'receipt.json'
        def ssl(*args):subprocess.run(['openssl',*map(str,args)],check=True)
        ssl('genpkey','-algorithm','ED25519','-out',key);ssl('pkey','-in',key,'-pubout','-out',pub)
        obj=dict(status='complete: bounded warm feasibility audit only; no production launch or inference of physical convergence',study=admission['study'],device=rows[0],
            hashes_sha256={str(f.relative_to(SRC.parent)):sha(f) for f in [*files,pub]},input_and_binary_hashes=admission['files_sha256'],sandbox=life['sandbox'],
            configuration='One warp per real identified cavity; 128 independently drawn parent records x 8 actual centers x two inventory-preserving starts in every timed cell. Input/geometry/H2D staged once, state/counters retained on device across arbitrary sweep chunks. Kernel and observations never substitute an inferred accepted-move rate for completed attempts.',
            protocol='Uniform global C-flat interior rank draws with replacement (native Lemire multiply/reject); same site/type=no-op; exact full periodic NH energy with first-shell frozen contributions; strict 64-bit positive-delta threshold floor(2^64 exp(-decimal_beta*dE)). Observe 7-site core species/occupation + all-interior species match EVERY sweep; integrate in U64. Device parent reductions and per-center/start cumulative bins permit exact windows, not just endpoint comparisons.',
            rng='Philox4x32-10 with constant 64-bit campaign key 0x4e482d4155444954, least-significant key word first. Counter (attempt lo,attempt hi,stream_id,wordblock); use x,y,z,w in order and trap rather than carry exhausted wordblock into another attempt. Immutable sid=((((b-8)*7+(R-1))*128+parent_rank)*8+center_rank)*2+start. Rejected rank draws consume only further words from this same attempt. PCG64/SeedSequence separate fixed per-stream init domain 0x5045524d. Pilot legacy streams NOT reused; see ../correctness/indices.json for actual within-cap legacy collisions.',
            qualification=rows[1],long_validation={k:v for k,v in long.items() if not k.startswith('full_H_windows_')},checkpoint_replay=replay,
            checkpoint='Single-writer uncompressed NPZ. Download state with all cached counts + absolute attempts/sweeps, accept/energy counters, current cumulative sums, measured active times. Save history of per-chain and on-device parent numerators, optional global-order match bitmasks, plan, stable IDs, actual parent IDs/centers, key, packet SHA256, cubin/source hashes. Rebuild immutable geometry/ref/thresholds from exact fixed packet; validate hashes and identity. fsync pending file, rename, sync Modal v2 mount commits the snapshot. Test included complete reads from separate Volume API + fresh-process replay. Active time is performance telemetry, hence intentionally excluded from bit-exact stochastic continuation comparison.',
            checkpoint_interval_seconds=60,cadence=cad,late_serialization_stress=late,
            statistical_limits='No fee-based production trial. Observed real early acceptance and throughput are not guarantees about equilibrated, late-time or other-temperature dynamics. Pilot RNG invalid as a global production addressing scheme. Cadence budget should use actual durable write, not restart reads on every save. Full late-layout serialization stress, if present, replicates early payloads and is not late physical data. Distributed cache warmth not controlled; fresh process is not a new hardware failure domain. All use of the L40S and host, including optional serialization sidecar, is contained in the one non-restarting sandbox.',
            accounting=dict(reserved_max_usd=admission['aggregate_max_usd'],client_request_to_teardown_seconds=life['client_lifecycle_s'],all_in_hourly_usd=admission['hourly_usd'],
                observed_compute_usd_at_client_duration=life['all_in_compute_usd_at_client_duration'],conservative_observed_estimate_including_FULL_storage_and_egress_reservation=str(D(life['all_in_compute_usd_at_client_duration'])+D(life['max_noncompute_reservation_usd'])),
                volume_final_primary_files_bytes=life['volume_final_bytes'],external_reads=life['verified_external'],invoice='not retrieved; no account-wide attribution claimed'),
            signature='Self-attested Ed25519 integrity receipt, not a provider signature. Decode receipt.sig.b64 and verify with openssl pkeyutl -verify -pubin -inkey receipt-public.pem -rawin -in receipt.json -sigfile decoded.sig')
        with receipt.open('x') as out:json.dump(obj,out,indent=2,allow_nan=False);out.write('\n')
        ssl('pkeyutl','-sign','-inkey',key,'-rawin','-in',receipt,'-out',sig)
        with (OUT/'receipt.sig.b64').open('x') as out:out.write(base64.b64encode(sig.read_bytes()).decode()+'\n')
        ssl('pkeyutl','-verify','-pubin','-inkey',pub,'-rawin','-in',receipt,'-sigfile',sig)
    print(json.dumps(obj['accounting'],indent=2))

if __name__=='__main__':main()
