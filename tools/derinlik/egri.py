# does more real training data help? same test, growing share of real examples
import sys,pickle; sys.argv=["x","../../data/derinlik/ornek.pkl"]; exec(open("sina.py").read().split("if __name__")[0]); P["num_threads"]=8; P["use_missing"]=False
W=[w for w in pickle.load(open("../../data/derinlik/z.pkl","rb"))[1] if w[8]!="vocals"]; X=np.where(np.isfinite(X),X,-999.)
f_=lambda s:sum(map(ord,s))*7%5; ws=np.array([f_(w[1]) for w in W]); wr=np.array([RF[w[2]] for w in W]); wm=np.array([w[0] for w in W]); sim=np.array([w[9] for w in W]); wy=np.clip([w[4] for w in W],-5,28); wx=np.stack([w[5] for w in W]); wx=np.where(np.isfinite(wx),wx,-999.); src=np.array([w[10] for w in W]); wk=np.array([w[3] for w in W])
us=np.array([w[1] for w in W])
def go(share,wt,simw=1.,lo=0.):
    p=np.full(len(W),np.nan); keep=(np.random.default_rng(3).random(1000)[wm%1000]<share)&(sim>=lo)
    for sf in range(5):
        for rf in range(3):
            k=(ws==sf)&(wr==rf)
            if not k.any(): continue
            t=(SF!=sf)&(RFi!=rf); u=(ws!=sf)&(wr!=rf)&keep
            p[k]=lgb.train(P,lgb.Dataset(np.vstack([X[t],wx[u]]),np.r_[y[t],wy[u]],weight=np.r_[np.full(t.sum(),simw),np.full(u.sum(),float(wt))]),300).predict(wx[k])
    r=[]
    for lim in (.6,0.):
        ok=[]
        for m in np.unique(wm):
            i=np.flatnonzero((wm==m)&(sim>=lim)); ok+=[(p[a]>p[b])==(wy[a]>wy[b]) for n,a in enumerate(i) for b in i[n+1:] if src[a]!=src[b] and wk[a]!=wk[b] and abs(wy[a]-wy[b])>=6 and abs(p[a]-p[b])>=3]
        r.append(f"{100*np.mean(ok):.1f} ({len(ok)})")
    print(f"gercek ornek payi %{share*100:.0f} agirlik {wt}: net {r[0]} | hepsi {r[1]} | hata {np.abs(p-wy).mean():.2f}",flush=True)
print("sarki",len(set(wm)))
for s in (0,.33,.66,1): go(s,6)
go(1,2); go(1,20)
