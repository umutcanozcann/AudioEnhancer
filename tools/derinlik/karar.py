"""The verdict against OLCUT.md, with the rule the app uses (front / back against the song's middle)."""
import sys,pickle; F=sys.argv[1:]; sys.argv=["x","../../data/derinlik/ornek.pkl"]; exec(open("sina.py").read().split("if __name__")[0]); P["num_threads"]=6
from audioenhancer.dsp.depth import stand
X=np.where(np.isfinite(X),X,-999.); W=[w for f in F for w in pickle.load(open(f,"rb"))[1]]; W=[w for w in W if w[8]!="vocals"]; A=len(W); LO=float(__import__('os').environ.get('BENZERLIK','.6')); W=[w for w in W if w[9]>=LO]; print('benzerlik >=',LO)
wy=np.clip([w[4] for w in W],-5,28); wx=np.stack([w[5] for w in W]); wx=np.where(np.isfinite(wx),wx,-999.); wp=np.full(len(W),np.nan); f_=lambda s:sum(map(ord,s))*7%5
ws=np.array([f_(w[1]) for w in W]); wr=np.array([RF[w[2]] for w in W]); REAL=float(__import__("os").environ.get("AGIRLIK","6"))   # weight of a real example
wo=wp.copy()                                        # without real examples, for comparison
for sf in range(5):
    for rf in range(3):
        k=(ws==sf)&(wr==rf)
        if not k.any(): continue
        t=(SF!=sf)&(RFi!=rf); u=(ws!=sf)&(wr!=rf)   # neither the song nor the hall of the test
        fit=lambda A,B,C,n: lgb.train({**P,"use_missing":False},lgb.Dataset(A,B,weight=C),n)
        wo[k]=fit(X[t],y[t],None,350).predict(wx[k])
        wp[k]=fit(np.vstack([X[t],wx[u]]),np.r_[y[t],wy[u]],np.r_[np.ones(t.sum()),np.full(u.sum(),REAL)],350).predict(wx[k])
fall=np.nanmedian(np.stack([w[5] for w in W])[:,[names.index(f"fall{b}_50") for b in range(5)]],1)
print("sarki",len({w[0] for w in W}),"enstruman",len(W),"/",A,"| ort. hata",np.abs(wp-wy).mean().round(1),"kayma",(wp-wy).mean().round(1))
def ev(name,q,rule):
    N=0;R=[];wrong=[]
    for m in sorted({w[0] for w in W}):
        i=[k for k,w in enumerate(W) if w[0]==m]; z=stand({k:q[k] for k in i},{}) if rule else {}
        for a in range(len(i)):
            for b in range(a+1,len(i)):
                u,v=i[a],i[b]
                if W[u][3]==W[v][3] or W[u][10]==W[v][10]: continue
                big=abs(wy[u]-wy[v])>=6; N+=big; said=(abs(z[u]-z[v])==2) if rule==1 else (z[u]!=z[v]) if rule==-1 else (abs(q[u]-q[v])>=rule) if rule else True
                if said:
                    ok=(q[u]>q[v])==(wy[u]>wy[v])
                    if big: R.append((W[u][1],ok))
                    wrong.append(not ok and abs(wy[u]-wy[v])>3)
    s=np.array([r[0] for r in R]); o=np.array([r[1] for r in R]); us=np.unique(s); g=np.random.default_rng(0); B=[]
    for _ in range(2000):
        r=g.choice(us,len(us)); B.append(sum(o[s==u].sum() for u in r)/max(1,sum((s==u).sum() for u in r)))
    print(f"{name:42s} cift {N} kapsam %{100*len(R)/N:.0f} dogru %{100*o.mean():.1f} [{100*np.percentile(B,2.5):.0f}-{100*np.percentile(B,97.5):.0f}] | soylenenin acikca yanlisi %{100*np.mean(wrong):.1f}")
ev("eski yontem",np.nan_to_num(fall),0); ev("taklitle egitilen, hepsi",wo,0); ev("yeni, hepsi",wp,0); ev("yeni, fark>=2",wp,2.); ev("yeni, fark>=3",wp,3.); ev("sahnedeki kural (onde/arkada)",wp,1)
import audioenhancer.dsp.depth as dp
ev("sahne: farkli bolge olan her cift",wp,-1)
for a in (1.,2.,2.5,3.): dp.APART=a; ev(f"  APART={a}: onde/arkada",wp,1); ev(f"  APART={a}: her fark",wp,-1)
for k in KINDS:
    i=np.array([w[3]==k for w in W]); 
    if i.sum(): print(f"  {k}: {i.sum()} hata {np.abs(wp-wy)[i].mean():.1f} kayma {(wp-wy)[i].mean():+.1f}",end="")
print()
