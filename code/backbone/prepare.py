from pathlib import Path
import sys,pickle,json
import numpy as np
from common import filters,sha,atomic_json,read

root=Path(sys.argv[1])
for ds in ['GDELT','ICEWS14','ICEWS05-15']:
    d=root/ds;arrays={s:read(d/(s+'.pickle')).astype('int64') for s in ['train','valid','test']}
    sets={s:set(map(tuple,a)) for s,a in arrays.items()}
    for s,a in arrays.items():assert len(sets[s])==len(a),(ds,s,'duplicates')
    for s,t in [('train','valid'),('train','test'),('valid','test')]:assert not sets[s]&sets[t],(ds,s,t,'overlap')
    maxima=np.max([a.max(0) for a in arrays.values()],axis=0);ne=int(max(maxima[0],maxima[2])+1);nr=int(maxima[1]+1);nt=int(maxima[3]+1)
    for name,parts in [('validation_filter',['train','valid']),('test_filter',['train','valid','test'])]:
        with (d/(name+'.pickle')).open('wb') as f:pickle.dump(filters([arrays[x] for x in parts],nr),f)
    atomic_json(d/'metadata_clean.json',{'sizes':[ne,nr*2,ne,nt],'counts':{s:len(a) for s,a in arrays.items()},'unique_disjoint':True,'sha256':{s:sha(d/(s+'.pickle')) for s in ['train','valid','test','validation_filter','test_filter']}})
    print(ds,'verified; filters saved',flush=True)
