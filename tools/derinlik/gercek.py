"""The same songs through the app's own separators (Demucs, Mega 53), on the processor only."""
import os,sys; TH=sys.argv[4] if len(sys.argv)>4 else "4"
if "gpu" not in sys.argv: os.environ["CUDA_VISIBLE_DEVICES"]="-1"
os.environ.update(OMP_NUM_THREADS=TH,MKL_NUM_THREADS=TH,OPENBLAS_NUM_THREADS="1")
import ctypes; k32=ctypes.WinDLL('kernel32'); k32.GetCurrentProcess.restype=ctypes.c_void_p; assert k32.SetPriorityClass(ctypes.c_void_p(k32.GetCurrentProcess()),0x40)   # idle: never in the way of the music
import time,pickle,warnings,numpy as np,soxr,torch; warnings.filterwarnings("ignore"); torch.set_num_threads(int(TH))
CPU="gpu" not in sys.argv; assert not (CPU and torch.cuda.is_available())
if CPU: torch.float16=torch.float32
R=os.path.abspath("../.."); sys.path.insert(0,R)
from audioenhancer.backends import mega_split; from audioenhancer.backends.orchestra_model import SOURCES,default_model_dir,SEP_LEN
import sarki,olc
dev="cpu" if CPU else "cuda"; md=default_model_dir(); sys.path.append(md); nets=[]
for f in SOURCES.values():
    ck=torch.load(f"{md}/weights/{f}.th",map_location="cpu",weights_only=False); n=ck["klass"](*ck["args"],**ck["kwargs"]); n.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in ck["state"].items()}); nets.append(n.to(dev).eval())
mega=mega_split.MegaSplitter(device=dev)
NAMEK={"piano":"keys","digital-piano":"keys","harpsichord":"keys","organ":"organ","accordion":"organ","synth":"synth","guitar":"guitar","electric-guitar":"guitar","acoustic-guitar":"guitar","harp":"guitar","banjo":"guitar","mandolin":"guitar","ukulele":"guitar","dobro":"guitar","sitar":"guitar",
 **dict.fromkeys(("violin","viola","cello","double-bass","bowed_strings"),"bowed"),**dict.fromkeys(("trumpet","trombone","french-horn","tuba","brass"),"brass"),**dict.fromkeys(("flute","clarinet","oboe","bassoon","saxophone","woodwind","harmonica"),"wood"),
 **dict.fromkeys(("bells","glockenspiel","marimba","wind-chimes","triangle"),"mallet"),**dict.fromkeys(("congas","tambourine","timpani","percussion"),"drums")}
def separate(m):                                    # [n,2] 16k -> {name: [n,2] 16k}
    x=soxr.resample(m,16000,44100); n=len(x); step=SEP_LEN*2//3; acc=np.zeros((4,n+SEP_LEN,2),np.float32); w=np.zeros((n+SEP_LEN,1),np.float32); h=np.hanning(SEP_LEN)[:,None].astype(np.float32)+1e-3
    mean,std=x.mean(),x.mean(1).std()+1e-8; X=np.pad((x-mean)/std,((0,SEP_LEN),(0,0)))
    with torch.inference_mode():
        for a in range(0,max(1,n-SEP_LEN//3),step):
            t=torch.from_numpy(X[a:a+SEP_LEN].T.astype(np.float32))[None].to(dev)
            for i in (0,1,3): acc[i,a:a+SEP_LEN]+=nets[i](t)[0,i].cpu().numpy().T*h
            w[a:a+SEP_LEN]+=h
    s=acc[:,:n]/w[:n]*std; o={"drums":s[0],"bass":s[1],"vocals":s[3]}; other=x-s[0]-s[1]-s[3]; o={k:soxr.resample(v,44100,16000) for k,v in o.items()}
    y=soxr.resample(other,44100,48000).astype(np.float32); W=245760; C=128666; y=np.pad(y,((C,W),(0,0))); full=soxr.resample(x,44100,48000); mega.reset(); parts={}
    for a in range(0,len(full),W):
        z,names=mega.split(y[a:a+C+W],W,float(np.sqrt(np.mean(full[a:a+W]**2)+1e-12)))
        for j,nm in enumerate(names):
            if nm: parts.setdefault(nm,np.zeros((len(full)+W,2),np.float32))[a:a+W]=z[:,2*j:2*j+2]
    for k,v in parts.items(): o[k]=soxr.resample(v,48000,16000)
    return {k:np.pad(v,((0,max(0,len(m)-len(v))),(0,0)))[:len(m)] for k,v in o.items()}
if __name__=="__main__":
    a,b,dst=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; S=sarki.songs(); RR=sarki.rooms(); real=["konzert","kucuk","arvedi","tiyatro"]; out=[]; t0=time.time()
    for i,seed in enumerate(range(a,b),1):
        g=np.random.default_rng(seed+10**6); s=list(S)[seed%len(S)]; r=real[g.integers(4)]; p=sarki.make((s,S[s]),RR[r],g)
        if len(p)<2: continue
        o=separate(sum(y for _,y,_ in p))
        for nm,z in o.items():
            e=np.sqrt((z**2).mean())
            if e<2e-3: continue
            c=[abs((z*y).sum())/np.sqrt((z**2).sum()*(y**2).sum()) for _,y,_ in p]; j=int(np.argmax(c))
            out.append((seed,s,r,p[j][0],p[j][2],olc.measure(z),olc.measure(p[j][1]),nm,NAMEK.get(nm,nm),float(c[j]),j))
        pickle.dump((olc.NAMES,out),open(dst,"wb")); print(f"islenen {i}/{b-a} kalan {(time.time()-t0)/i*(b-a-i)/60:.1f} dk",flush=True)
    print("BITTI",len(out))
