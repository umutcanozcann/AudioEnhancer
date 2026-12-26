"""Learn from everything and write audioenhancer/dsp/depth_trees.npz"""
import sys; sys.argv=["x","../../data/derinlik/ornek.pkl"]; exec(open("sina.py").read().split("if __name__")[0])
from audioenhancer.dsp import depth
X=np.where(np.isfinite(X),X,-999.); R=[w for f in ("z","u") for w in pickle.load(open(f"../../data/derinlik/{f}.pkl","rb"))[1] if w[8]!="vocals"]; A_=np.stack([w[5] for w in R]); wt=np.array([6. if len(w)<13 else 1. for w in R])   # u: many looks at one song
m=lgb.train({**P,"use_missing":False,"num_threads":8},lgb.Dataset(np.vstack([X,np.where(np.isfinite(A_),A_,-999.)]),np.r_[y,np.clip([w[4] for w in R],-5,28)],weight=np.r_[np.ones(len(X)),wt]),350); T=m.dump_model()["tree_info"]; N=max(2*t["num_leaves"] for t in T)
A={k:np.zeros((len(T),N),d) for k,d in (("feature","i4"),("limit","f8"),("left","i4"),("right","i4"),("value","f8"))}
for i,t in enumerate(T):
    n=[0]
    def go(q):
        j=n[0]; n[0]+=1
        if "leaf_value" in q: A["feature"][i,j]=-1; A["value"][i,j]=q["leaf_value"]
        else: A["feature"][i,j]=q["split_feature"]; A["limit"][i,j]=q["threshold"]; A["left"][i,j]=go(q["left_child"]); A["right"][i,j]=go(q["right_child"])
        return j
    go(t["tree_structure"])
np.savez_compressed("../../audioenhancer/dsp/depth_trees.npz",**A); q=depth.Trees(); r=np.random.default_rng(1).integers(0,len(X),300)
print("en buyuk fark",max(abs(q(X[i])-v) for i,v in zip(r,m.predict(X[r]))))
