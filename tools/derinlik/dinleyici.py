# Watch fed as the model program feeds it: 96 kHz windows of 4.48 s, instruments in slots
import sys,time,threading,numpy as np,soxr,olc,sarki; from audioenhancer.dsp import depth
S=sarki.songs(); R=sarki.rooms(); sarki.S=40; g=np.random.default_rng(5); W=[]
for song,room in (("sl13","konzert"),("ch03","arvedi")):
    p=sarki.make((song,S[song]),R[room],g); w=depth.Watch(96000,["drums","bass","other","vocals"])
    fx={"drums":0,"bass":1}; slot=4; N=["","" ,"","" ]+[""]*10; big=np.zeros((40*96000,28),np.float32); true={}
    for j,(k,y,c) in enumerate(p):
        i=fx.pop(k,None)
        if i is None: i=slot; slot+=1; N[i]=k+str(j)
        else: N[i]=k
        big[:,2*i:2*i+2]=soxr.resample(y,16000,96000)[:len(big)]; true[N[i]]=round(float(c),1)
    keep=big.copy(); ms=[]
    for a in range(0,len(big)-430080,430080):
        t=time.perf_counter(); w._take(big[a:a+430080],N[4:]); ms.append(1000*(time.perf_counter()-t))
    assert np.array_equal(big,keep); print(song,"pencere basina ms",np.round(ms).astype(int).tolist()); print("  gercek C50",dict(sorted(true.items(),key=lambda v:-v[1]))); print("  olculen   ",{k:round(v,1) for k,v in sorted(w.score.items(),key=lambda v:-v[1])}); print("  sahnede   ",{k:("arka","orta","on")[v] for k,v in w.result.items()})
