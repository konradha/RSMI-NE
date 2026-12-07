"""One bounded non-restarting timing sandbox per named card. Never runs a campaign."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal as D
import hashlib
import json
from pathlib import Path
import time

IMAGE='im-1aUX0dAUmmZQ583Ohg7Icu'   # cached image used in the stock-glass experiments
LIFE=365
CPU,GIB=1,2
STUDY='direct-pts-pilot-benchmark-v1'
CARDS={'L40S':89,'H100':90}
SRC=Path(__file__).resolve().parent
OUT=SRC.parent/'results/direct-pts-pilot/gpu'


def utc(): return datetime.now(timezone.utc).isoformat()

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p,data):
    with p.open('x') as f: json.dump(data,f,indent=2);f.write('\n')


def main():
    import modal
    from modal.stream_type import StreamType
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('private',type=Path);args=p.parse_args()
    root=args.private.resolve();files=[root/'fixtures.zip',*(root/f'sm{a}.cubin' for a in CARDS.values()),SRC/'pts_gpu_measure.py']
    assert all(0 < f.stat().st_size < 2**20 for f in files)
    selected={k:str(v) for k,v in modal.Workspace.from_context().billing.rates().items()
              if k in ('gpu_hour_cost_l40s','gpu_hour_cost_h100','mem_gib_hour_cost_sandbox','cpu_hour_cost_sandbox','egress_gib_cost')}
    prices={g:D(selected['gpu_hour_cost_'+g.lower()])+CPU*D(selected['cpu_hour_cost_sandbox'])+GIB*D(selected['mem_gib_hour_cost_sandbox']) for g in CARDS}
    cap=sum(prices.values())*LIFE/3600+D(16)/1024*D(selected['egress_gib_cost'])
    if cap>D(1):raise ValueError('Aggregate lifecycle reservation exceeds $1; not launched')
    OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/'admission.json',dict(utc=utc(),study=STUDY,image=IMAGE,modal_sdk=modal.__version__,
         lifecycle_seconds_max_per_sandbox=LIFE,hard_cpu_physical_cores=CPU,hard_memory_gib=GIB,
         number_of_sandboxes_max=len(CARDS),outbound_network='blocked',retry='none',egress_allowance_mib_aggregate=16,
         rates=selected,all_in_price_usd_per_hour={g:str(v) for g,v in prices.items()},aggregate_usd_max=str(cap),
         public_pricing_reference='https://modal.com/pricing',payload_sha256={f.name:sha(f) for f in files},
         source_sha256={f.name:sha(f) for f in [SRC/'pts_gpu_prepare.py',SRC/'pts_gpu_kernel.cu',Path(__file__)]}))
    app=modal.App.lookup(STUDY,create_if_missing=True)
    def run(g):
        start=time.monotonic(); sb=None; rec=dict(device_requested=g,requested_utc=utc(),status='failed')
        try:
            # The exclusive admission receipt and unique sandbox name guard duplicate launches.
            sb=modal.Sandbox.create('/bin/sleep',str(LIFE),name=STUDY+'-'+g.lower(),app=app,image=modal.Image.from_id(IMAGE),
                gpu='H100!' if g=='H100' else g,cpu=(CPU,CPU),memory=(1024*GIB,1024*GIB),block_network=True,timeout=LIFE,
                tags={'study':STUDY})
            rec.update(sandbox=sb.object_id,created_utc=utc());remote='/tmp/pts-microbench';fs=sb.filesystem
            fs.make_directory(remote)
            for f in (files[0],root/f'sm{CARDS[g]}.cubin',files[-1]):fs.copy_from_local(f,remote+'/'+f.name)
            cmd=sb.exec('/opt/conda/bin/python','-u',files[-1].name,g,workdir=remote,timeout=LIFE-10,stderr=StreamType.STDOUT,bufsize=1)
            observed=[];volume=0;message=[]
            with (OUT/(g+'.jsonl')).open('x') as out:
                for line in cmd.stdout:
                    volume+=len(line.encode());assert volume<2**20
                    try: row=json.loads(line)
                    except ValueError:
                        message.append(line.rstrip());continue
                    k=row['kind'];assert k in ('device','qualified','timing','complete')
                    if k=='timing':assert 'qualified' in observed
                    else:observed.append(k)
                    out.write(line if line.endswith('\n') else line+'\n');out.flush()
            code=cmd.wait();rec.update(exec_code=code,output_bytes=volume)
            if code!=0 or observed!=['device','qualified','complete']:raise RuntimeError('timing execution failed: '+'; '.join(message[-4:]))
            rec['status']='complete'
        except Exception as e:
            rec['failure']=str(e)[:800]
        finally:
            if sb is not None:rec['terminated_code']=sb.terminate(wait=True)
            rec.update(finished_utc=utc(),client_lifecycle_seconds=time.monotonic()-start)
            save(OUT/(g+'-lifecycle.json'),rec)
        print(g,rec['status'],rec.get('failure',''),flush=True)
    with ThreadPoolExecutor(len(CARDS)) as pool:list(pool.map(run,CARDS))


if __name__=='__main__':main()
