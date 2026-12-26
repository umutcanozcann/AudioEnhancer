"""Final trees + the honest test on songs the app's own separators took apart.
A song and a room of the test are always unknown to the trees that judge it."""
import sys,glob,pickle; sys.argv=["x","../../data/derinlik/ornek.pkl"]; exec(open("sina.py").read().split("if __name__")[0])
import io,contextlib
X=np.where(np.isfinite(X),X,-999.); SFf=lambda s:sum(map(ord,s))*7%5
TR=lambda F,t,n=350,o="regression":lgb.train({**P,"objective":o,"use_missing":False},lgb.Dataset(F,t),n)
W=[]
for p in sorted(glob.glob("../../data/derinlik/g[012].pkl")): W+=pickle.load(open(p,"rb"))[1]
W=[w for w in W if w[8]!="vocals" and w[9]>=.6]                 # the stem really is that instrument
wy=np.clip([w[4] for w in W],-5,28); wx=np.where(np.isfinite(np.stack([w[5] for w in W])),np.stack([w[5] for w in W]),-999.) if W else None
print("gercek ayristirici: sarki",len({w[0] for w in W}),"enstruman",len(W))
oof=np.full(len(y),np.nan); err=np.full(len(y),np.nan); wp=np.full(len(W),np.nan); we=np.full(len(W),np.nan)
for sf in range(5):
    for rf in range(3):
        te=(SF==sf)&(RFi==rf); tr=(SF!=sf)&(RFi!=rf); m=TR(X[tr],y[tr]); oof[te]=m.predict(X[te])
        # expected error: from inside the training part, never from the test
        h=np.flatnonzero(tr); a=SF[h]%2==0; e=np.zeros(len(h)); q=(TR(X[h[a]],y[h[a]],200),TR(X[h[~a]],y[h[~a]],200)); e[~a]=np.abs(q[0].predict(X[h[~a]])-y[h[~a]]); e[a]=np.abs(q[1].predict(X[h[a]])-y[h[a]])
        me=TR(X[h],e,120); err[te]=me.predict(X[te])
        k=np.array([SFf(w[1])==sf and RF[w[2]]==rf for w in W],bool) if W else []
        if np.any(k): wp[k]=m.predict(wx[k]); we[k]=me.predict(wx[k])
s=RFi<3
def zones(p,e,t,cuts,cap):
    ok=e<=cap; z=np.digitize(p,cuts); return ok,z
def pairs2(p,e,yy,mm,ss,kk,cap,margin,gap=6):
    out=[];n=0
    for m in np.unique(mm):
        i=np.flatnonzero(mm==m)
        for a in range(len(i)):
            for b in range(a+1,len(i)):
                u,v=i[a],i[b]
                if abs(yy[u]-yy[v])<gap or kk[u]==kk[v]: continue
                n+=1
                if max(e[u],e[v])<=cap and abs(p[u]-p[v])>=margin: out.append((ss[u],0,(p[u]>p[v])==(yy[u]>yy[v])))
    return out,n
def show(name,A,n):
    o=np.array([a[2] for a in A]); t=np.array([a[0] for a in A]); us=np.unique(t); g=np.random.default_rng(0); B=[]
    for _ in range(2000):
        r=g.choice(us,len(us)); B.append(sum(o[t==u].sum() for u in r)/max(1,sum((t==u).sum() for u in r)))
    print(f"{name:40s} cift {n:5d} kapsam %{100*len(A)/n:.0f} dogru %{100*o.mean():.1f} [{100*np.percentile(B,2.5):.0f}-{100*np.percentile(B,97.5):.0f}]")
if __name__=="__main__":
    S0=(oof[s],err[s],y[s],mix[s],song[s],kind[s])
    for cap in (99,5,4.5,4): 
        for mg in (0,2,3): show(f"taklit  hata<={cap} fark>={mg}",*pairs2(*S0,cap,mg))
    if W:
        T=(wp,we,wy,np.array([w[0] for w in W]),np.array([w[1] for w in W]),np.array([w[3] for w in W]))
        for cap in (99,5,4.5,4):
            for mg in (0,2,3): show(f"GERCEK  hata<={cap} fark>={mg}",*pairs2(*T,cap,mg))
        print("ort. hata",np.abs(wp-wy).mean().round(2),"kayma",(wp-wy).mean().round(2))
        for k in KINDS:
            i=T[5]==k
            if i.sum(): print(k,i.sum(),"hata",np.abs(wp-wy)[i].mean().round(1),"kayma",(wp-wy)[i].mean().round(1))
