"""Draw warm benchmark parents from their individual native release / TRAIN masks. No other cohort read."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

root=Path(__file__).resolve().parents[1]

def sha(file):
    with file.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main(staged,runs,dest):
    dest.mkdir(exist_ok=True,parents=True); receipts=[]
    warm=json.loads((root/'results/direct-pts-pilot/references.json').read_text())
    for r in warm:
        b=r['index'];assert b in (8,9)
        rng=np.random.default_rng(9071408+b)
        f=staged/f'b{b:02}.npy';gf=staged/f'g{b:02}.npy'
        assert sha(f)==r['staged_sha256']
        rows=np.flatnonzero(np.load(gf)<2);assert len(rows)==8192
        pick=rng.choice(rows,size=128,replace=False)
        ref=np.load(f,mmap_mode='r')[pick]
        assert ref.shape==(128,20,20,20) and all(np.array_equal(np.bincount(a.ravel()),[2000,2400,3600]) for a in ref)
        centers=np.array([rng.choice(8000,size=8,replace=False) for _ in pick],dtype=np.uint16)
        source=runs/r['archive'];assert sha(source)==r['archive_sha256']
        with np.load(source) as s:ids=np.column_stack([s['chain_seed'][pick],s['chain_id'][pick]])
        assert len(np.unique(ids,axis=0))==128
        p=dest/f'b{b:02}.npz';np.savez(p,states=ref,ids=ids,centers=centers,beta=r['beta']);receipts.append(dict(beta=r['beta'],archive=r['archive'],source_sha256=r['archive_sha256'],group_mask_sha256=sha(gf),row_seed=9071408+b,ordered_native_rows=pick.tolist(),packet_sha256=sha(p),center_sha256=hashlib.sha256(centers.tobytes()).hexdigest(),parents=128,centers_per_parent=8))
    out=root/'results/direct-pts-audit';out.mkdir(exist_ok=True,parents=True);(out/'inputs.json').write_text(json.dumps(receipts,indent=2)+'\n')
    print([(r['beta'],r['parents'],r['packet_sha256']) for r in receipts])

if __name__=='__main__':main(*(Path(x) for x in sys.argv[1:]))
