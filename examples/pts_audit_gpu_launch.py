"""One exclusive, no-retry, warm-only L40S sandbox, metered host, anonymous durable Volume v2."""
from datetime import datetime,timezone
from decimal import Decimal as D
import hashlib
import json
from pathlib import Path
import time
import modal
from modal.stream_type import StreamType

SRC=Path(__file__).resolve().parent
PRIVATE=Path('/home/fritz/rsmi-work/direct-pts-audit')
OUT=SRC.parent/'results/direct-pts-audit/gpu'
IMAGE='im-1aUX0dAUmmZQ583Ohg7Icu'
STUDY='direct-pts-resident-warm-audit-v1'
LIFE=2400
CPU,GIB=1,3

def utc():return datetime.now(timezone.utc).isoformat()
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(p,x):
    with p.open('x') as out:json.dump(x,out,indent=2,allow_nan=False);out.write('\n')

def main():
    inputs=[PRIVATE/'inputs'/f'b{b:02}.npz' for b in (8,9)]
    code=[SRC/n for n in ('pts_audit_gpu.cu','pts_audit_gpu_driver.py','pts_audit_gpu_fixture.py','pts_audit_gpu_worker.py')]
    files=inputs+code+[PRIVATE/'gpu/sm89.cubin'];assert sum(f.stat().st_size for f in files)<4*2**20
    keys=('gpu_hour_cost_l40s','mem_gib_hour_cost_sandbox','cpu_hour_cost_sandbox','egress_gib_cost','volume_storage_gib_month_cost')
    rates={k:D(str(v)) for k,v in modal.Workspace.from_context().billing.rates().items() if k in keys};assert len(rates)==len(keys)
    hourly=rates[keys[0]]+GIB*rates[keys[1]]+CPU*rates[keys[2]]
    # Dedicated volume, experiment files bounded to <1 GiB including simultaneous generations; reserve entire month, beyond the four-day billed deletion tail.
    storage=rates[keys[4]];traffic=D('.25')*rates[keys[3]];cap=hourly*LIFE/3600+storage+traffic
    if cap>D('3'):raise RuntimeError('aggregate admission exceeds $3')
    OUT.mkdir(exist_ok=True,parents=True)
    save(OUT/'admission.json',dict(utc=utc(),study=STUDY,hardware='exactly one L40S, no retries or functions',image=IMAGE,
         lifecycle_seconds_max=LIFE,hard_host_cpu=CPU,hard_host_gib=GIB,volume='anonymous durable Modal Volume v2 (single mount); expires after context exits; at most 1 GiB-month reserved',
         egress_reservation_gib='.25',rates={k:str(v) for k,v in rates.items()},hourly_usd=str(hourly),compute_max_usd=str(hourly*LIFE/3600),storage_max_usd=str(storage),
         test_traffic_max_usd=str(traffic),aggregate_max_usd=str(cap),files_sha256={f.name:sha(f) for f in files+[Path(__file__)]},
         modal_sdk=modal.__version__,cuda_compile='nvcc 12.8.93 -O3 -std=c++17 -arch=sm_89 -cubin',protocol='60 s between completed durable save/next deadline + <=128 R7 sweeps slack in cadence experiment'))
    rec=dict(requested_utc=utc(),status='failed',verified_external=[]);start=time.monotonic();sb=None
    try:
        app=modal.App.lookup(STUDY,create_if_missing=True)
        with modal.Volume.ephemeral(version=2) as vol:
            rec['volume_id']=vol.object_id
            try:
                sb=modal.Sandbox.create('/bin/sleep',str(LIFE),name=STUDY,app=app,image=modal.Image.from_id(IMAGE),gpu='L40S',
                    cpu=(CPU,CPU),memory=(1024*GIB,1024*GIB),block_network=True,timeout=LIFE,volumes={'/checkpoints':vol},tags={'study':STUDY})
                rec.update(sandbox=sb.object_id,created_utc=utc());remote='/tmp/resident';fs=sb.filesystem;fs.make_directory(remote)
                for f in files:fs.copy_from_local(f,remote+'/'+f.name)
                cmd=sb.exec('/opt/conda/bin/python','-u','pts_audit_gpu_worker.py','audit',workdir=remote,timeout=LIFE-30,stderr=StreamType.STDOUT,bufsize=1,
                            env={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'})
                messages=[];observed=[];expected={};count=0
                with (OUT/'L40S.jsonl').open('x') as out:
                    for line in cmd.stdout:
                        count+=len(line.encode());assert count<4*2**20
                        try:row=json.loads(line)
                        except ValueError:messages.append(line.rstrip());continue
                        k=row['kind'];assert k in ('device','qualified','timing','checkpoint','replay','long_chain','cadence','complete')
                        if k not in ('device','qualified'):assert 'qualified' in observed
                        observed.append(k);out.write(line if line.endswith('\n') else line+'\n');out.flush()
                        if k in ('cadence','checkpoint'):expected[row['artifact']]=(row['sha256'],row['bytes'])
                        print(k, {i:row[i] for i in ('beta','r','sweeps','period') if i in row},flush=True)
                        if k=='checkpoint' and row['artifact']=='b8r1.npz':
                            # Read via independent Volume service, not the sandbox's filesystem/cache.
                            data=b''.join(vol.read_file('/b8r1.npz'));assert hashlib.sha256(data).hexdigest()==row['sha256']
                            with (PRIVATE/'gpu/b8r1.npz').open('xb') as f:f.write(data)
                            rec['verified_external'].append(dict(file='b8r1.npz',bytes=len(data),sha256=row['sha256']))
                rec.update(exec_code=cmd.wait(),stdout_bytes=count,observed=observed)
                if rec['exec_code'] or observed.count('timing')!=14 or observed.count('cadence')!=2 or observed[-1]!='complete':
                    raise RuntimeError('worker incomplete: '+'; '.join(messages[-16:]))
                a=expected['cadence.npz'];data=b''.join(vol.read_file('/cadence.npz'));assert (hashlib.sha256(data).hexdigest(),len(data))==a
                rec['verified_external'].append(dict(file='cadence.npz',bytes=len(data),sha256=a[0]));rec['volume_final_bytes']=sum(x[1] for x in expected.values())
                assert rec['volume_final_bytes']<2**30 and sum(x['bytes'] for x in rec['verified_external'])+count<256*2**20
                rec['status']='complete'
            finally:
                if sb:rec['terminated_code']=sb.terminate(wait=True)
    except Exception as e:
        rec['error']=str(e)[:3200];raise
    finally:
        elapsed=time.monotonic()-start;rec.update(finished_utc=utc(),client_lifecycle_s=elapsed,all_in_compute_usd_at_client_duration=str(D(str(elapsed))*hourly/3600),
            max_noncompute_reservation_usd=str(storage+traffic),cost_status='resource usage estimate; not provider invoice')
        save(OUT/'lifecycle.json',rec)

if __name__=='__main__':main()
