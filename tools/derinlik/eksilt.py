import sys; sys.argv=["x","../../data/derinlik/ornek.pkl"]; exec(open("sina.py").read().split("if __name__")[0]); P["num_threads"]=5
n=np.array(names); has=lambda *a: np.array([x.startswith(a) for x in n])
s=RFi<3
cv(X[:,~has("coh")],"sag-sol bilgisi olmadan"); cv(X[:,has("coh")],"yalniz sag-sol")
import lightgbm
p=cv(np.nan_to_num(X,nan=-999.),"bosluk=-999 (tumu)")
b=lambda v:np.digitize(v,[6,14]); T=np.zeros((3,3),int); np.add.at(T,(b(y[s]),b(p[s])),1); print("gercek arka/orta/on x tahmin arka/orta/on\n",(100*T/T.sum(1,keepdims=True)).round(0))
