"""The app's behaviour replayed on whole songs: what the stage would show, against the truth.
Every song is judged by trees that know neither the song nor the hall."""
import sys,pickle; sys.argv=["x","../../data/derinlik/ornek.pkl"]; exec(open("sina.py").read().split("if __name__")[0]); P["num_threads"]=8; P["use_missing"]=False
import audioenhancer.dsp.depth as dp
ok=lambda A:np.where(np.isfinite(A),A,-999.); X=ok(X); f_=lambda s:sum(map(ord,s))*7%5; L=lambda f:pickle.load(open("../../data/derinlik/"+f,"rb"))[1]
Z=[w for w in L("z.pkl") if w[8]!="vocals"]; U=[w for w in L("u.pkl") if w[8]!="vocals"]
arr=lambda W:(ok(np.stack([w[5] for w in W])),np.clip([w[4] for w in W],-5,28),np.array([f_(w[1]) for w in W]),np.array([RF[w[2]] for w in W]))
zx,zy,zs,zr=arr(Z); ux,uy,us,ur=arr(U); p=np.full(len(U),np.nan); pure=np.full(len(U),np.nan)
def side(w):                                        # is it a sound of its own, or a piece of a neighbour?
    n=w[13]; louder=[a for a in n if a[2]>1]; g=lambda i,A:max([a[i] for a in A],default=0.)
    return [w[12],g(0,n),g(1,n),g(0,louder),g(1,louder),g(2,n),len(n)]
sx=np.array([side(w) for w in U],float); sim=np.array([w[9] for w in U]); song_=np.array([w[1] for w in U])
for sf in range(5):
    for rf in range(3):
        k=(us==sf)&(ur==rf)
        if not k.any(): continue
        t=(SF!=sf)&(RFi!=rf); v=(zs!=sf)&(zr!=rf); p[k]=lgb.train(P,lgb.Dataset(np.vstack([X[t],zx[v]]),np.r_[y[t],zy[v]],weight=np.r_[np.ones(t.sum()),np.full(v.sum(),6.)]),350).predict(ux[k])
        h=(us!=sf)&(ur!=rf)
        if h.sum()>200: pure[k]=lgb.train({**P,"num_leaves":7,"min_child_samples":60,"feature_fraction":.8},lgb.Dataset(sx[h],np.minimum(sim[h],.95)),80).predict(sx[k])
pure=np.nan_to_num(pure,nan=1.); M=sorted({w[0] for w in U}); print("sarki",len(M),"| parca benzerligi tahmini ile gercegi arasindaki uyum",np.corrcoef(pure,sim)[0,1].round(2))
def play(name,a=.4,apart=1.5,gate=0.,skip=(),two=False):
    dp.APART=apart; R=[];N=0;w3=[];pt=[0,0]
    for m in M:
        I=[i for i,w in enumerate(U) if w[0]==m]; sc={};pu={};was={}
        for e in sorted({U[i][11] for i in I}):
            for i in I:
                if U[i][11]!=e or U[i][7] in skip: continue
                n=U[i][7]; sc[n]=p[i] if n not in sc else (1-a)*sc[n]+a*p[i]; pu[n]=pure[i] if n not in pu else (1-a)*pu[n]+a*pure[i]
            was=dp.stand({n:v for n,v in sc.items() if pu[n]>=gate},was)
        # truth of a stem: the instrument that fills most of it, over the song
        tr={}
        for n in sc:
            J=[i for i in I if U[i][7]==n]; q=[U[i][10] for i in J]; b=max(set(q),key=q.count); j=next(i for i in J if U[i][10]==b); tr[n]=(uy[j],b,U[j][3])
        O=list(sc); pt[1]+=len(O); pt[0]+=len(was)
        for x_,g in enumerate(O):
            for h in O[x_+1:]:
                if tr[g][1]==tr[h][1] or tr[g][2]==tr[h][2]: continue
                d=tr[g][0]-tr[h][0]; big=abs(d)>=6; N+=big
                if g in was and h in was and was[g]!=was[h] and (not two or abs(was[g]-was[h])==2):
                    r=(was[g]>was[h])==(d>0)
                    if big: R.append((U[I[0]][1],r,abs(was[g]-was[h])))
                    w3.append(not r and abs(d)>3)
    s=np.array([r[0] for r in R]);o=np.array([r[1] for r in R]);z=np.array([r[2] for r in R]); q=np.unique(s); g=np.random.default_rng(0); B=[]
    for _ in range(1500): c=g.choice(q,len(q)); B.append(sum(o[s==u].sum() for u in c)/max(1,sum((s==u).sum() for u in c)))
    print(f"{name:44s} cift {N} kapsam %{100*len(R)/N:.0f} dogru %{100*o.mean():.1f} [{100*np.percentile(B,2.5):.0f}-{100*np.percentile(B,97.5):.0f}] | onde-arkada %{100*o[z==2].mean():.1f} ({(z==2).sum()}) | acikca yanlis %{100*np.mean(w3):.1f} | konumu soylenen {pt[0]}/{pt[1]}",flush=True)
if __name__=="__main__":
    B=("bass","double-bass"); play("simdiki kural"); play("bassiz",skip=B)
    for ap in (1.,1.5,2.): play(f"bassiz APART={ap} yalniz onde/arkada",apart=ap,skip=B,two=True)
