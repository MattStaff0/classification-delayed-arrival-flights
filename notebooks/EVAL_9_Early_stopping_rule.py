# EVAL-9: should early stopping watch log loss or PR-AUC? Read-only: writes nothing. Takes about 20 minutes.
# For each window, both rules choose a tree count on the validation month, and PR-AUC is measured on the month after.
# Uses only months before Sep 2025, so no scored month is involved. 35 months stands in for 36, which would need Jul 2022.
# Settings are MOD-2's course settings, because the paper's settings are not tuned yet (MOD-6).
# Run from the project root: uv run python notebooks/EVAL_9_Early_stopping_rule.py
import sys,time; sys.path.insert(0,".")
import pandas as pd, xgboost as xgb
from sklearn.metrics import average_precision_score as ap
from src.rolling_evaluation import load_months
from src.ensemble import xgboost_model as X
class Both(xgb.callback.TrainingCallback):
    def after_iteration(self,model,epoch,log):
        l=log["validation_0"]["logloss"]; a=log["validation_0"]["aucpr"]
        self.bl=min(range(len(l)),key=l.__getitem__); self.ba=max(range(len(a)),key=a.__getitem__)
        # each rule's stopping point is fixed at its first 100-round gap
        if not hasattr(self,"sl") and epoch-self.bl>=100: self.sl=self.bl
        if not hasattr(self,"sa") and epoch-self.ba>=100: self.sa=self.ba
        return hasattr(self,"sl") and hasattr(self,"sa")
h=X.load_params("reports/xgboost/mod2_metrics.json",[]); F=X.FEATURES+["Month"]
for val,w in [(v,w) for w in (3,6,9,12,18,24,35) for v in ("2025-07","2024-12") if not (w==35 and v=="2024-12")]:
    p=pd.Period(val); t0=time.time()
    T=load_months([str(m) for m in pd.period_range(p-w,p-1,freq="M")]); V=load_months([val]); S=load_months([str(p+1)])
    y,yv,ys=(d.pop("ArrDel15") for d in(T,V,S)); _,S=X.encode(T,S,F); T,V=X.encode(T,V,F)
    cb=Both(); f={**X.FIXED_PARAMS,"eval_metric":["logloss","aucpr"],"n_estimators":1500,"callbacks":[cb]}; f.pop("early_stopping_rounds")
    m=X.build_model(f,h); m.fit(T,y,eval_set=[(V,yv)],verbose=False)
    sl,sa=getattr(cb,"sl",cb.bl)+1,getattr(cb,"sa",cb.ba)+1
    g=lambda k:ap(ys,m.predict_proba(S,iteration_range=(0,k))[:,1])
    a,b=g(sl),g(sa); print(f"next={p+1} window={w} late train/val/next={y.mean():.3f}/{yv.mean():.3f}/{ys.mean():.3f} logloss: {sl} trees {a:.4f} | aucpr: {sa} trees {b:.4f} | diff {b-a:+.4f} {time.time()-t0:.0f}s",flush=True)
