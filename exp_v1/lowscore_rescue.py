"""lowscore-rescue. Measured result: NO GAIN, so the best variant is the production rule and select() below is kit.baseline.
The rescue experiment that was measured (out-of-fold -0.0012) follows as the five modules it was run from, in run order:
python cache.py; python exp.py (uses bld.py, feats.py, an.py); python fit.py; python off.py.
NOTE: they were run as separate files; this concatenation itself was not executed as one file."""
import kit
def select(key):
    return kit.baseline(key)


# ===================== cache.py =====================
# import kit, numpy as np, pickle
# from joblib import Parallel, delayed
# H=kit.WINDOW
# def rowx(curve):
#     a=np.full(H+2,np.nan)
#     for p in curve:
#         if p is not None:
#             r=int(round(p[1]))
#             if 0<=r<H+2: a[r]=p[0]
#     return a
# import metric
# def truth(key,C):
#     row = kit.labels(key)
#     zone = metric._parse_zone(row["zone"])
#     tr = metric._Parts(metric._parse_curves(row["curves"], ValueError, key))
#     out = [];V=[]
#     for y, cands in C:
#         zc = zone.copy()
#         zc[:, 1] = np.maximum(zc[:, 1], y)
#         zc[:, 3] = np.minimum(zc[:, 3], y + H)
#         zc = zc[zc[:, 3] > zc[:, 1]]
#         G = tr.window(zc) if len(zc) else []
#         F = np.zeros((len(cands), len(G))); val=np.zeros(len(cands),bool)
#         for i, (e, q, curve) in enumerate(cands):
#             if curve is None or not len(zc):
#                 continue
#             parts, part = [], []
#             for p in list(curve) + [None]:
#                 if p is None:
#                     if len(part) >= 2:
#                         parts.append(np.array(part, float))
#                     part = []
#                 else:
#                     part.append([p[0], p[1] + y])
#             c = metric._prepare(parts, zc) if parts else None
#             val[i]=c is not None
#             for j, g in enumerate(G):
#                 if c is not None:
#                     F[i, j] = metric._pair_f(c, g)
#         out.append((y, F)); V.append(val)
#     return out,V
# def one(key):
#     C=kit.candidates(key); Ft=kit.features(key); E=kit.embeddings(key); T,V=truth(key,C)
#     out=[]
#     for (y,cands),f,e,(y2,F),val in zip(C,Ft,E,T,V):
#         ok=np.array([c is not None and kit.length(c)>=60 for _,_,c in cands],bool)
#         s=np.array([a*b for a,b,_ in cands]); ex=np.array([a for a,_,_ in cands]); q=np.array([b for _,b,_ in cands])
#         R=np.array([rowx(c) if c is not None else np.full(H+2,np.nan) for _,_,c in cands]).reshape(len(cands),H+2)
#         ln=np.array([kit.length(c) if c is not None else 0 for _,_,c in cands])
#         out.append(dict(y=y,ok=ok,s=s,ex=ex,q=q,R=R.astype(np.float32),len=ln,feat=f,emb=np.asarray(e,np.float32),F=F,valid=val))
#     return key,out
# if __name__=="__main__":
#     res=Parallel(n_jobs=8)(delayed(one)(k) for k in kit.WELLS)
#     pickle.dump(dict(res),open("cache.pkl","wb"))
#     print("done")

# ===================== an.py =====================
# import kit, numpy as np, pickle, pandas as pd
# from scipy.optimize import linear_sum_assignment
# D=pickle.load(open("cache.pkl","rb"))
# def wscore(F,idx):
#     n_g=F.shape[1]; n_p=len(idx)  # idx must be valid-only
#     if n_g==0: return None
#     if n_p==0: return 0.,0,n_g,0
#     S=F[idx]; r,c=linear_sum_assignment(-S); ok=S[r,c]>=.5; p=ok.sum()
#     return S[r,c][ok].sum()/(p+.5*(n_g-p)+.5*(n_p-p)),p,n_g-p,n_p-p
# def proxy(sel):  # sel: key-> list of index arrays per window
#     v=[];m=[]
#     for k in kit.WELLS:
#         ws=[wscore(w['F'],sel[k][i]) for i,w in enumerate(D[k])]
#         ws=[x[0] for x in ws if x is not None]
#         v.append(np.mean(ws) if ws else np.nan); m.append(kit.mode(k))
#     v=np.array(v); return kit.mixed(v[~np.isnan(v)],np.array(m)[~np.isnan(v)]),v
# if __name__=="__main__":
#     base={k:[np.flatnonzero(w['ok']&(w['s']>=.4)) for w in D[k]] for k in kit.WELLS}
#     print("proxy baseline",proxy(base)[0])
#     # oracle rescue: greedily add low cands with positive gain
#     orc={};npos=0;nlow=0;nw=0;ng0=0;sp_in_empty=0
#     for k in kit.WELLS:
#         orc[k]=[]
#         for w,b in zip(D[k],base[k]):
#             idx=list(b); F=w['F']
#             if F.shape[1]==0: orc[k].append(np.array(idx,int)); ng0+=1; sp_in_empty+=len(idx); continue
#             nw+=1
#             low=np.flatnonzero(w['ok']&(w['s']<.4)); nlow+=len(low)
#             cur=wscore(F,idx)[0]
#             while True:
#                 best=None
#                 for i in low:
#                     if i in idx: continue
#                     g=wscore(F,idx+[i])[0]-cur
#                     if g>1e-9 and (best is None or g>best[0]): best=(g,i)
#                 if best is None: break
#                 idx.append(best[1]); cur+=best[0]; npos+=1
#             orc[k].append(np.array(idx,int))
#     print("oracle rescue",proxy(orc)[0],"added",npos,"of low",nlow,"windows",nw,"empty-truth windows",ng0,sp_in_empty)
#     # oracle drop too
#     for lo in [.3,.35,.45,.5]:
#         print(lo,proxy({k:[np.flatnonzero(w['ok']&(w['s']>=lo)) for w in D[k]] for k in kit.WELLS})[0])

# ===================== feats.py =====================
# import kit, numpy as np
# H=kit.WINDOW
# NAMES=None
# def window_feats(key, W, i):
#     """W: list of window dicts (y,ok,s,ex,q,R,len,feat,emb). returns (low idx, X) for window i. Test-time only."""
#     global NAMES
#     w=W[i]; s=w['s']; ok=w['ok']
#     K=np.flatnonzero(ok&(s>=.4)); L=np.flatnonzero(ok&(s<.4))
#     if not len(L): return L,np.zeros((0,0))
#     R=w['R']; width=kit.MODES[key]['width']; md=['rgb','bilevel','palette'].index(kit.mode(key))
#     ymap={v['y']:j for j,v in enumerate(W)}
#     def adj(dy):
#         j=ymap.get(w['y']+dy)
#         if j is None: return None
#         v=W[j]; k=np.flatnonzero(v['ok']&(v['s']>=.4))
#         return v,k
#     up,dn=adj(-H),adj(H)
#     def unit(e): return e/(np.linalg.norm(e,axis=1,keepdims=True)+1e-6)
#     eK=unit(w['emb'][K][:,:64]) if len(K) else None
#     rows=[]
#     for a in L:
#         r=R[a]; m=~np.isnan(r); n=m.sum(); yy=np.flatnonzero(m)
#         f=list(w['feat'][a])
#         x=r[m]
#         base=[s[a],w['ex'][a],w['q'][a],w['len'][a],n,yy.min(),yy.max(),(yy.max()-yy.min())/H,np.mean(x)/width,np.std(x),
#               np.abs(np.diff(x)).mean() if n>1 else 0,len(K),len(L),(s[L]>s[a]).sum(),width,md,len(W)]
#         # geometry vs kept
#         if len(K):
#             d=np.abs(R[K][:,m]-x[None]); d=np.where(np.isnan(d),1e3,d)
#             mn=d.min(0)
#             geo=[(mn>4).mean(),(mn>12).mean(),np.median(mn),(d<=4).mean(1).max(),(d<=12).mean(1).max(),(mn>4).sum()*2]
#             cs=eK@unit(w['emb'][[a]][:,:64])[0]; geo+=[cs.max()]
#         else: geo=[1,1,1e3,0,0,n*2,-1]
#         # vs higher-scored low
#         hi=L[s[L]>s[a]]
#         if len(hi):
#             d=np.abs(R[hi][:,m]-x[None]); d=np.where(np.isnan(d),1e3,d); geo+=[(d<=4).mean(1).max()]
#         else: geo+=[0]
#         # continuation
#         cont=[]
#         for v,top in ((up,True),(dn,False)):
#             touches=(yy.min()<=20) if top else (yy.max()>=H-22)
#             xe=np.nanmean(x[:8]) if top else np.nanmean(x[-8:])
#             c=[float(touches),-1,-1,-1,-1]
#             if v is not None:
#                 V,k=v; c[1]=len(k)
#                 if len(k):
#                     RR=V['R'][k]; seg=RR[:,H-30:] if top else RR[:,:30]
#                     has=(~np.isnan(seg)).any(1)
#                     if has.any():
#                         xs=np.array([np.nanmean(q) for q in seg[has]])
#                         dd=np.abs(xs-xe); c[2]=min(dd.min(),500.)
#                         # is that end already continued by a kept cand of this window?
#                         if len(K):
#                             segK=R[K][:,:30] if top else R[K][:,H-30:]
#                             hk=(~np.isnan(segK)).any(1)
#                             j=dd.argmin()
#                             c[3]=min(np.abs(np.array([np.nanmean(q) for q in segK[hk]])-xs[j]).min(),500.) if hk.any() else 500.
#                         else: c[3]=500.
#                     c[4]=(unit(V['emb'][k][:,:64])@unit(w['emb'][[a]][:,:64])[0]).max()
#             cont+=c
#         rows.append(base+f+geo+cont)
#     NAMES=['s','ex','q','len','nrows','ymin','ymax','span','xrel','xstd','rough','nK','nL','rankL','width','mode','nwin']+kit.FEATURES+\
#       ['novel4','novel12','meddist','maxco4','maxco12','novelpx','cosK','coLow']+[p+t for p in('up_','dn_') for t in('touch','nk','dx','dxK','cos')]
#     return L,np.array(rows,float)

# ===================== bld.py =====================
# import kit,numpy as np,feats
# from an import wscore,D
# base={k:[list(np.flatnonzero(w['ok']&(w['s']>=.4))) for w in D[k]] for k in kit.WELLS}
# def build(k):
#     out=[]
#     for i,w in enumerate(D[k]):
#         L,X=feats.window_feats(k,D[k],i)
#         if not len(L): continue
#         F=w['F']; b=[j for j in base[k][i] if w['valid'][j]]
#         g=np.zeros(len(L))
#         if F.shape[1]:
#             cur=wscore(F,b)[0]
#             for n,a in enumerate(L):
#                 g[n]=(wscore(F,b+[a])[0]-cur) if w['valid'][a] else 0
#         else: g[:]=np.nan
#         out.append((k,i,L,X,g))
#     return out

# ===================== exp.py =====================
# import kit,numpy as np,pickle,feats,time
# import multiprocessing as mp
# from bld import build,D
# t0=time.time(); print(len(build(kit.WELLS[0])),time.time()-t0,flush=True)
# with mp.get_context('fork').Pool(8) as pool: T=[t for r in pool.imap(build,kit.WELLS,chunksize=4) for t in r]
# print(time.time()-t0,flush=True)
# feats.window_feats(kit.WELLS[0],D[kit.WELLS[0]],0)
# pickle.dump((T,feats.NAMES),open("table.pkl","wb"))
# g=np.concatenate([t[4] for t in T]); print("low cands",len(g),"gain>0",(g>0).sum(),"gain<0",(g<0).sum(),"no-truth window",np.isnan(g).sum())

# ===================== fit.py =====================
# import kit, numpy as np, pickle, lightgbm as lgb, sys
# from an import wscore, D
# T,NAMES=pickle.load(open("table.pkl","rb"))
# def proxy(sel, keys):
#     v=[];m=[]
#     for k in keys:
#         ws=[wscore(w['F'],[j for j in sel[k][i] if w['valid'][j]]) for i,w in enumerate(D[k])]
#         ws=[x for x in ws if x is not None]
#         if ws: v.append(np.mean([x[0] for x in ws])); m.append(kit.mode(k))
#     return kit.mixed(v,m)
# base={k:[list(np.flatnonzero(w['ok']&(w['s']>=.4))) for w in D[k]] for k in kit.WELLS}
# keyT=np.array([t[0] for t in T for _ in t[2]]); X=np.vstack([t[3] for t in T]); g=np.concatenate([t[4] for t in T])
# fold=np.array([kit.FOLDS[k] for k in keyT])
# y=(np.nan_to_num(g)>1e-9).astype(int)
# P=dict(n_estimators=300,learning_rate=.03,num_leaves=15,min_child_samples=30,subsample=.8,subsample_freq=1,colsample_bytree=.7,reg_lambda=5,verbose=-1,n_jobs=8)
# def fit(tr): return lgb.LGBMClassifier(**P).fit(X[tr],y[tr])
# def select(p, keys, t):
#     sel={k:[list(b) for b in base[k]] for k in keys}; off=0; added=0
#     ks=set(keys)
#     for (k,i,L,Xw,gw) in T:
#         pp=p[off:off+len(L)]; off+=len(L)
#         if k not in ks: continue
#         R=D[k][i]['R']; add=[]
#         for n in np.argsort(-pp):
#             if pp[n]<t: break
#             a=L[n]; m=~np.isnan(R[a]); dup=False
#             for b in add:
#                 d=np.abs(R[b][m]-R[a][m]); 
#                 if (np.nan_to_num(d,nan=1e3)<=4).mean()>.5: dup=True;break
#             if not dup: add.append(a)
#         sel[k][i]+=add; added+=len(add)
#     return sel,added
# TH=[.2,.25,.3,.35,.4,.45,.5,.55,.6,.7,.8,2]
# oof=np.zeros(len(y)); final={}; chosen=[]
# for f in range(5):
#     te=fold==f; tr=~te
#     inner=np.zeros(len(y))
#     for f2 in range(5):
#         if f2==f: continue
#         inner[fold==f2]=fit(tr&(fold!=f2)).predict_proba(X[fold==f2])[:,1]
#     trk=[k for k in kit.WELLS if kit.FOLDS[k]!=f]
#     sc=[proxy(select(inner,trk,t)[0],trk) for t in TH]
#     t=TH[int(np.argmax(sc))]; chosen.append(t)
#     print(f,"inner",np.round(np.array(sc)-sc[-1],4),"->",t,flush=True)
#     oof[te]=fit(tr).predict_proba(X[te])[:,1]
#     tek=[k for k in kit.WELLS if kit.FOLDS[k]==f]
#     s,a=select(oof,tek,t); final.update(s); print("  added",a)
# from sklearn.metrics import roc_auc_score, average_precision_score
# print("AUC",roc_auc_score(y,oof),"AP",average_precision_score(y,oof),"pos rate",y.mean())
# print("proxy base",proxy(base,kit.WELLS),"oof rescue",proxy(final,kit.WELLS))
# 
# pickle.dump((final,oof,chosen),open("final.pkl","wb"))

# ===================== off.py =====================
# import kit,pickle,sys
# from concurrent.futures import ProcessPoolExecutor
# final,oof,chosen=pickle.load(open("final.pkl","rb"))
# for k in kit.WELLS:
#     C=kit.candidates(k)
#     kit.write("pred_rescue",k,[(y,[cands[j][2] for j in final[k][i]]) for i,(y,cands) in enumerate(C)])
# b=kit.score("pred_baseline"); n=kit.score("pred_rescue")
# print(n.groupby("mode")["Curve-PQ"].mean()-b.groupby("mode")["Curve-PQ"].mean())
# print(kit.paired(n,b), chosen)