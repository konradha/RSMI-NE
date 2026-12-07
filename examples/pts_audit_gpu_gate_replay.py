"""Read an independently downloaded audit checkpoint, not a simulator or launcher."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from pts_audit_controller import CellDecider,frame_core_hits


def main(path,inputs,out):
    with np.load(path) as z:
        m=json.loads(str(z['meta']));b,r=m['b'],m['r'];packet=inputs/f'b{b:02}.npz'
        assert hashlib.sha256(packet.read_bytes()).hexdigest()==m['packet']
        with np.load(packet) as a:ids,centers=a['ids'],a['centers']
        np.testing.assert_array_equal(z['parent_ids'],np.repeat(ids,16,axis=0));np.testing.assert_array_equal(z['centers'],np.repeat(centers.ravel(),2))
        np.testing.assert_array_equal(z['slots'],np.arange(2048));np.testing.assert_array_equal(z['stream_ids'],((b-8)*7+r-1)*2048+np.arange(2048))
        ctl=CellDecider(b,r,ids,centers);local=np.indices((2*r+1,)*3).reshape(3,-1).T-r;local=local[(local**2).sum(axis=1)<=r*r];core=(local**2).sum(axis=1)<=1
        anchors=np.stack(np.unravel_index(centers.ravel(),(20,)*3),axis=-1)
        sites=np.ravel_multi_index(((anchors[:,None]+local[None,:])%20).transpose(2,0,1),(20,)*3)
        ranks=np.repeat(np.nonzero(core[np.argsort(sites,axis=1)])[1].reshape(-1,7),2,axis=0)
        decisions=[];blocked=False
        for t in ctl.events:
            if t>m['sweep']:break
            key=f'bin{t}'
            if key not in z or (t in ctl.frames and f'field{t}' not in z):blocked=True;break
            sums=z[key].reshape(128,8,2,3);np.testing.assert_array_equal(sums.sum(axis=1),z[f'parent{t}'])
            h=frame_core_hits(z[f'field{t}'],ranks) if t in ctl.frames else None
            d=ctl.ingest(t,sums[...,0],h)
            if d:decisions.append(d)
            if ctl.terminal:break
        assert decisions
        rec=dict(scope='counterfactual online stop from measured full-width GPU checkpoint, not a production verdict',source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),beta_index=b,R=r,checked_complete_chains=2048,source_sweeps=m['sweep'],analysis_looks=len(decisions),edges=ctl.cursor,missing_later_edge=blocked,decisions=decisions)
        out.write_text(json.dumps(rec,indent=2)+'\n');print(decisions[-1])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('inputs',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.checkpoint,a.inputs,a.out)
