import os; os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import sys,time,numpy as np; from concurrent.futures import ProcessPoolExecutor
import sarki,olc
def init():
    import ctypes; k32=ctypes.WinDLL('kernel32'); k32.GetCurrentProcess.restype=ctypes.c_void_p; assert k32.SetPriorityClass(ctypes.c_void_p(k32.GetCurrentProcess()),0x40)   # idle: never in the way of the music
    global S,R; S=sarki.songs(); R=sarki.rooms()
def job(seed):
    g=np.random.default_rng(seed); s=list(S)[g.integers(len(S))]; r=list(R)[g.integers(len(R))]
    p=sarki.make((s,S[s]),R[r],g)
    if len(p)<2: return []
    q=sarki.split(np.stack([y for _,y,_ in p]),g)
    return [(seed,s,r,k,c,olc.measure(z),olc.measure(y)) for (k,y,c),z in zip(p,q)]
if __name__=="__main__":
    N=int(sys.argv[1]); t=time.time(); out=[]; init(); print("sarki",len(S),{k:len(v) for k,v in S.items()},"\noda",{k:len(v) for k,v in R.items()},{k:np.percentile([olc.c50(i,16000) for i in v],[0,50,100]).round(1).tolist() for k,v in R.items()},flush=True)
    with ProcessPoolExecutor(int(sys.argv[2]),initializer=init) as ex:
        for i,v in enumerate(ex.map(job,range(N),chunksize=4),1):
            out+=v
            if i%100==0: print(f"islenen {i}/{N} kalan {(time.time()-t)/i*(N-i)/60:.1f} dk",flush=True)
    import pickle; olc.measure(np.random.default_rng(0).standard_normal((32000,2))*.1); pickle.dump((olc.NAMES,out),open(sys.argv[3],"wb")); print("BITTI",len(out),f"{time.time()-t:.0f} sn")
