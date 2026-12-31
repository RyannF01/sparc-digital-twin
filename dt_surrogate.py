import numpy as np, time, json
from dt_physics import solve
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error

rng=np.random.default_rng(7)
N=4000
# sample operating space: B[T], Ip[MA], ne[1e20], Paux[MW]
B=rng.uniform(8,13,N); Ip=rng.uniform(5,10,N); ne=rng.uniform(1,4,N); P=rng.uniform(5,30,N)
X=np.column_stack([B,Ip,ne,P])
t0=time.perf_counter()
Y=np.array([solve(*x)[2] for x in X])          # Q from the 0-D iterative solve
t_phys=(time.perf_counter()-t0)/N
print(f"0-D physics solve: {t_phys*1e6:.1f} us/point over {N} samples")

ntr=int(0.8*N)
mlp=make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64,64),max_iter=4000,random_state=0))
mlp.fit(X[:ntr],Y[:ntr])
pred=mlp.predict(X[ntr:]); true=Y[ntr:]
print(f"Surrogate (MLP 64-64): R^2={r2_score(true,pred):.4f}, MAE={mean_absolute_error(true,pred):.3f} in Q")
t0=time.perf_counter(); _=mlp.predict(X[ntr:]); t_sur=(time.perf_counter()-t0)/len(true)
print(f"Surrogate eval: {t_sur*1e6:.2f} us/point  ->  speedup ~{t_phys/t_sur:.0f}x")

# polynomial surrogate (degree 3) for the browser explorer -- embeddable coefficients
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
sc=StandardScaler().fit(X[:ntr]); Xs=sc.transform(X)
poly=PolynomialFeatures(3); Xp=poly.fit_transform(Xs[:ntr])
lin=LinearRegression().fit(Xp,Y[:ntr])
predp=lin.predict(poly.transform(Xs[ntr:]))
print(f"Polynomial surrogate (deg 3): R^2={r2_score(true,predp):.4f}  (used in the browser explorer)")
json.dump({"mean":sc.mean_.tolist(),"scale":sc.scale_.tolist(),
           "powers":poly.powers_.tolist(),"coef":lin.coef_.tolist(),"intercept":float(lin.intercept_)},
          open("/home/claude/_surrogate.json","w"))

# ---- figures ----
import matplotlib as mpl; mpl.use("Agg"); import matplotlib.pyplot as plt
mpl.rcParams.update({"font.family":"DejaVu Sans","axes.edgecolor":"#5b6470","axes.linewidth":0.9,
 "text.color":"#2b303a","axes.labelcolor":"#2b303a","xtick.color":"#2b303a","ytick.color":"#5b6470"})
GREEN="#2F6F4F"; AMBER="#D08A3E"; NAVY="#1F3A5F"; GREY="#5b6470"

# Fig A: surrogate accuracy
fig,ax=plt.subplots(figsize=(5.4,5.2)); fig.subplots_adjust(left=0.14,right=0.96,top=0.9,bottom=0.12)
ax.scatter(true,pred,s=9,color=GREEN,alpha=0.5,edgecolor="none")
lim=[0,max(true.max(),pred.max())*1.05]; ax.plot(lim,lim,color=GREY,lw=1.2,ls=(0,(4,3)))
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
ax.set_xlabel("Q from 0-D physics model",fontsize=10); ax.set_ylabel("Q from AI surrogate",fontsize=10)
ax.grid(True,color="#e6e8ec",lw=0.7); ax.set_axisbelow(True)
for sp in("top","right"): ax.spines[sp].set_visible(False)
ax.set_title(f"Surrogate reproduces the physics (R\u00b2 = {r2_score(true,pred):.3f})",loc="left",fontsize=11.5,fontweight="bold",color="#1b1f27",pad=8)
fig.text(0.14,0.015,f"Held-out test set (N={len(true)}). Surrogate ~{t_phys/t_sur:.0f}\u00d7 faster than the iterative solve.",fontsize=7.2,color=GREY)
fig.savefig("/home/claude/dt_surrogate.png",dpi=200,facecolor="white")

# Fig B: physics map Q vs density for a few heating powers (B,Ip at SPARC nominal)
ne_ax=np.linspace(1,4,120)
fig,ax=plt.subplots(figsize=(8.2,4.6)); fig.subplots_adjust(left=0.1,right=0.97,top=0.87,bottom=0.13)
for Pa,c in [(5,"#9C3B3B"),(11,GREEN),(20,AMBER)]:
    Qs=[solve(12.2,8.7,n,Pa)[2] for n in ne_ax]
    ax.plot(ne_ax,Qs,color=c,lw=2.4,label=f"P_aux = {Pa} MW")
ax.axhline(1,color=GREY,lw=1,ls=(0,(4,3))); ax.text(4,1.1,"Q = 1 (breakeven)",ha="right",fontsize=8,color=GREY)
ax.axvline(3.0,color=GREY,lw=0.8,ls=":"); ax.text(2.97,ax.get_ylim()[1],"SPARC\n~3\u00d710\u00b2\u2070",ha="right",va="top",fontsize=7.5,color=GREY)
ax.set_xlabel("Electron density  n$_e$  (10$^{20}$ m$^{-3}$)",fontsize=10); ax.set_ylabel("Fusion gain  Q",fontsize=10)
ax.set_xlim(1,4); ax.grid(True,color="#e6e8ec",lw=0.7); ax.set_axisbelow(True)
for sp in("top","right"): ax.spines[sp].set_visible(False)
ax.legend(loc="upper left",frameon=False,fontsize=9.3)
ax.set_title("0-D performance map: fusion gain vs. density and heating power",loc="left",fontsize=12,fontweight="bold",color="#1b1f27",pad=10)
fig.text(0.1,0.015,"SPARC geometry (Creely 2020), B=12.2 T, Ip=8.7 MA, H98=1. IPB98(y,2) confinement + Bosch-Hale D-T. Illustrative 0-D model.",fontsize=7,color=GREY)
fig.savefig("/home/claude/dt_performance.png",dpi=200,facecolor="white")
print("figs ok")
