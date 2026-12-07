"""Draw pilot references and centers from immutable admitted TRAIN parent rosters."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

root = Path(__file__).resolve().parents[1]
out = root/'results/direct-pts-pilot'
roster = root/'results/buffered-static-gate1/roster.npz'
index = json.loads((root/'results/opening-mechanism/inputs.json').read_bytes())

def sha(f):
    with f.open('rb') as h: return hashlib.file_digest(h, 'sha256').hexdigest()

def main(staged, dest):
    dest.mkdir(parents=True, exist_ok=True)
    assert sha(roster) == index['roster_sha256']
    receipts = []
    with np.load(roster) as z:
        for b in (8, 9):
            info = index['rows'][b]; rng = np.random.default_rng(809761+b)
            sel = np.flatnonzero((z['beta_index']==b) & (z['group']<2))
            ordered = sel[np.argsort(z['native_rows'][sel])]; assert len(ordered)==8192
            s = ordered[rng.choice(len(ordered), size=8, replace=False)]
            rows, ids = z['native_rows'][s], z['ids'][s]
            centers = np.array([rng.choice(8000, size=2, replace=False) for _ in s], dtype='uint16')
            f = staged/f'b{b:02}.npy'; assert sha(f) == info['staged_sha256']
            states = np.load(f,mmap_mode='r')[rows]
            assert all(np.array_equal(np.bincount(x.ravel(),minlength=3),[2000,2400,3600]) for x in states)
            packet = dest/f'b{b:02}.npz'
            np.savez(packet,states=states,centers=centers,ids=ids,beta=np.array(info['beta']))
            receipts.append(dict(index=b,beta=info['beta'],archive=info['source'],archive_sha256=info['archive_sha256'],staged_sha256=info['staged_sha256'],rows=rows.tolist(),ids=ids.tolist(),centers=centers.tolist(),file_sha256=sha(packet)))
    (out/'references.json').write_text(json.dumps(receipts,indent=2)+'\n')
    print('Staged',[(r['index'],len(r['ids'])) for r in receipts],flush=True)

if __name__=='__main__': main(*(Path(x) for x in sys.argv[1:]))
