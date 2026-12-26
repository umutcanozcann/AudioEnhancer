"""The same songs through the whole Orchestra on the graphics card. Runs only while the
app is closed; stops as soon as it is opened. Continues where it left off.
Songs of 60 s, judged every 4.48 s on the last 20 s, as the app does it."""
import os,sys,time,pickle,subprocess,ctypes
k32=ctypes.WinDLL('kernel32'); k32.GetCurrentProcess.restype=ctypes.c_void_p; k32.SetPriorityClass(ctypes.c_void_p(k32.GetCurrentProcess()),0x4000)
def app(): return "audioenhancer.model_host" in subprocess.run(["powershell","-NoProfile","-c","(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\").CommandLine"],capture_output=True,text=True).stdout
def card():
    a=subprocess.run(["nvidia-smi","--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout.split(","); return int(a[0]),int(a[1])
if "calis" not in sys.argv:                       # the one that waits; the worker is a program of its own
    while True:
        calm=0
        while calm<6: calm=calm+1 if not app() and card()[0]<6000 and card()[1]<25 else 0; time.sleep(10)
        print("ekran karti bos, basliyor",flush=True)
        if subprocess.run([sys.executable,__file__,"calis"]).returncode!=3: sys.exit()
import numpy as np,soxr,torch; torch.cuda.set_per_process_memory_fraction(.75)
sys.path.insert(0,os.path.abspath("../..")); from audioenhancer.backends.orchestra_model import OrchestraStreamer,SOURCES,HOP
import sarki,olc; sarki.S=60; from gercek_ad import NAMEK
DST="../../data/derinlik/u.pkl"; out=pickle.load(open(DST,"rb"))[1] if os.path.exists(DST) else []; done={w[0] for w in out}
S=sarki.songs(); RR=sarki.rooms(); real=["konzert","kucuk","arvedi","tiyatro"]; todo=[s for s in range(1000,1093) if s not in done]
m=OrchestraStreamer(split=True,forward=True,num_steps=8,dehiss=True); t0=time.time()
for i,seed in enumerate(todo,1):
    if app(): print("uygulama acildi, birakildi",flush=True); m.close(); sys.exit(3)
    g=np.random.default_rng(seed+10**6); s=list(S)[seed%len(S)]; r=real[g.integers(4)]; p=sarki.make((s,S[s]),RR[r],g)
    if len(p)<2: continue
    x=soxr.resample(sum(y for _,y,_ in p),16000,48000).astype(np.float32); n=len(x); m.reset(); acc={}; at=0
    x=np.pad(x,((0,2*HOP),(0,0))); names=("",)*m.slots
    for a in range(0,len(x),HOP):
        y=m.infer_stems(x[a:a+HOP]); ev=m.events
        if len(y):
            if ev: names=ev[-1][1]
            for j,nm in enumerate(tuple(SOURCES)+tuple(names)):
                if nm: acc.setdefault(nm,np.zeros((len(x)+HOP,2),np.float32))[at:at+len(y)]=y[:,2*j:2*j+2]
            at+=len(y)
    T=[soxr.resample(z[:n],48000,16000)[:len(p[0][1])] for z in acc.values()]; N=list(acc); K=len(T[0]); hop=71680
    for e in range(12*16000,K+1,hop):                # what the app knows at this moment
        a=max(0,e-20*16000); L=[z[a:e] for z in T]; E=[float(np.sqrt((z**2).mean())) for z in L]; mixe=float(np.sqrt((sum(L)**2).mean()))+1e-9
        env=[np.sqrt((z[:len(z)//400*400]**2).sum(1).reshape(-1,400).mean(1)) for z in L]
        for j,nm in enumerate(N):
            if nm=="other" or E[j]<1e-3: continue
            c=[abs((L[j]*y[a:e]).sum())/np.sqrt((L[j]**2).sum()*(y[a:e]**2).sum()+1e-12) for _,y,_ in p]; q=int(np.argmax(c))
            near=[(abs(float((L[j]*L[h]).sum()))/np.sqrt((L[j]**2).sum()*(L[h]**2).sum()+1e-12),float(np.corrcoef(env[j],env[h])[0,1]),E[h]/E[j]) for h in range(len(N)) if h!=j and E[h]>1e-3]
            out.append((seed,s,r,p[q][0],p[q][2],olc.measure(L[j]),None,nm,NAMEK.get(nm,nm),float(c[q]),q,e/16000,20*np.log10(E[j]/mixe),near))
    pickle.dump((olc.NAMES,out),open(DST,"wb")); print(f"islenen {i}/{len(todo)} kalan {(time.time()-t0)/i*(len(todo)-i)/60:.1f} dk VRAM {torch.cuda.max_memory_allocated()/1e9:.1f} GB",flush=True)
print("BITTI",len(out),flush=True)
