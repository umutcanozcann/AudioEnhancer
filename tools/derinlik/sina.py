"""Which of two instruments is further back? On songs and rooms never seen in training."""
import pickle,sys,numpy as np,lightgbm as lgb
from sarki import KINDS
names,D=pickle.load(open(sys.argv[1],"rb")); use=sys.argv[2] if len(sys.argv)>2 else "ayrilmis"
mix=np.array([d[0] for d in D]); song=np.array([d[1] for d in D]); room=np.array([d[2] for d in D]); kind=np.array([d[3] for d in D]); y=np.clip([d[4] for d in D],-5,28)
X=np.stack([d[5 if use=="ayrilmis" else 6] for d in D]); K=np.eye(len(KINDS),dtype=np.float32)[[KINDS.index(k) for k in kind]]
print(use,"ornek",len(D),"sarki",len(set(song)))
P=dict(objective="regression",learning_rate=.04,num_leaves=15,min_child_samples=30,feature_fraction=.3,bagging_fraction=.7,bagging_freq=1,lambda_l2=5,num_threads=8,verbose=-1,deterministic=True)
SF=np.array([sum(map(ord,s))*7%5 for s in song]); RF={"konzert":0,"kucuk":1,"tiyatro":1,"arvedi":2,"yapay":3}; RFi=np.array([RF[r] for r in room])
def pairs(p,sel,gap=6):
    out=[]
    for m in np.unique(mix[sel]):
        i=np.flatnonzero((mix==m)&sel)
        for a in range(len(i)):
            for b in range(a+1,len(i)):
                u,v=i[a],i[b]
                if abs(y[u]-y[v])>=gap and kind[u]!=kind[v]: out.append((song[u],abs(p[u]-p[v]),(p[u]>p[v])==(y[u]>y[v])))
    return out
def report(name,A,rng=np.random.default_rng(0)):
    s=np.array([a[0] for a in A]); m=np.array([a[1] for a in A]); ok=np.array([a[2] for a in A])
    t=[]
    for cov in (1,.8,.6):
        k=m>=np.quantile(m,1-cov); us=np.unique(s); B=[]
        g={u:(ok[k&(s==u)].sum(),(k&(s==u)).sum()) for u in us}
        for _ in range(1000):
            r=[g[u] for u in rng.choice(us,len(us))]; B.append(sum(a for a,_ in r)/max(1,sum(b for _,b in r)))
        t.append(f"%{cov*100:.0f} kapsam: {100*ok[k].mean():.1f} [{100*np.percentile(B,2.5):.0f}-{100*np.percentile(B,97.5):.0f}]")
    print(f"{name:34s} cift {len(A):5d} | "+" | ".join(t),flush=True)
def cv(F,label):
    pred=np.full(len(y),np.nan)
    for sf in range(5):
        for rf in range(3):
            te=(SF==sf)&(RFi==rf); tr=(SF!=sf)&(RFi!=rf)
            if te.sum(): pred[te]=lgb.train(P,lgb.Dataset(F[tr],y[tr]),350).predict(F[te])
    s=~np.isnan(pred); report(label,pairs(np.nan_to_num(pred),s)); print("   hata ort.",np.abs(pred-y)[s].mean().round(2),"dB; hep ortalamayi soyleyen",np.abs(y[s]-y[s].mean()).mean().round(2)); return pred
if __name__=="__main__":
    i=[names.index(f"fall{b}_50") for b in range(5)]; f=np.nanmedian(X[:,i],1); s=RFi<3; report("eski yontem (sonme hizi)",pairs(np.nan_to_num(f),s))
    p=cv(np.hstack([X,K]),"yeni, tur bilgili"); cv(X,"yeni, tur bilgisiz")
    for k in ("sl","ch"): report("  "+k,pairs(np.nan_to_num(p),s&np.char.startswith(song,k)))
    for r in ("konzert","kucuk","tiyatro","arvedi"): report("  "+r,pairs(np.nan_to_num(p),room==r))
    n=np.char.startswith(song,"sl"); q=lgb.train(P,lgb.Dataset(np.hstack([X,K])[n],y[n]),350).predict(np.hstack([X,K])); report("  egitim Slakh -> nefesliler",pairs(q,~n&s))
