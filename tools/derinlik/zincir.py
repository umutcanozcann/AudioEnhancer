"""The same songs through the whole Orchestra on the graphics card. Runs only while the
app is closed; stops as soon as it is opened. Continues where it left off."""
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
import sarki,olc; from gercek_ad import NAMEK
DST="../../data/derinlik/z.pkl"; out=pickle.load(open(DST,"rb"))[1] if os.path.exists(DST) else []; done={w[0] for w in out}
S=sarki.songs(); RR=sarki.rooms(); real=["konzert","kucuk","arvedi","tiyatro"]; todo=[s for s in range(200,900) if s not in done]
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
    for nm,z in acc.items():
        z=soxr.resample(z[:n],48000,16000); k=min(len(z),len(p[0][1])); z=z[:k]; e=np.sqrt((z**2).mean())
        if e<2e-3 or nm=="other": continue
        c=[abs((z*y[:k]).sum())/np.sqrt((z**2).sum()*(y[:k]**2).sum()) for _,y,_ in p]; j=int(np.argmax(c))
        out.append((seed,s,r,p[j][0],p[j][2],olc.measure(z),olc.measure(p[j][1]),nm,NAMEK.get(nm,nm),float(c[j]),j))
    pickle.dump((olc.NAMES,out),open(DST,"wb")); print(f"islenen {i}/{len(todo)} kalan {(time.time()-t0)/i*(len(todo)-i)/60:.1f} dk VRAM {torch.cuda.max_memory_allocated()/1e9:.1f} GB",flush=True)
print("BITTI",len(out),flush=True)
