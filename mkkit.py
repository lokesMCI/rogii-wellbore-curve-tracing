
import json,random,collections
import wells
val=open('val.txt').read().split(); cal=open('cal.txt').read().split()
random.seed(20261219)
by=collections.defaultdict(list)
for k in sorted(val): by[wells.meta(k)['mode']].append(k)
secret=[]; pub=list(cal)
for m,ks in by.items():
    random.shuffle(ks); h=len(ks)//2; secret+=ks[:h]; pub+=ks[h:]
open('secret.txt','w').write('\n'.join(sorted(secret)))
pub=sorted(pub); open('kit/wells.txt','w').write('\n'.join(pub))
folds={}; cnt=collections.Counter()
for k in pub:
    m=wells.meta(k)['mode']; folds[k]=cnt[m]%5; cnt[m]+=1
json.dump(folds,open('kit/folds.json','w'))
info=lambda ks:{k:{'mode':wells.meta(k)['mode'],'width':wells.meta(k)['width'],'height':wells.meta(k)['height']} for k in ks}
json.dump(info(pub),open('kit/modes.json','w'))
print(len(pub),len(secret),cnt, collections.Counter(wells.meta(k)['mode'] for k in secret))

