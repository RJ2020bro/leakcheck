#!/usr/bin/env python3
# Claude Science — the python cells of one conversation, exported 2026-12-20 04:14 UTC
# assembled by Claude Science from its record of each cell (the cell's code as read back after it ran) — the code that RAN, nothing re-derived but for ACCOUNT-ID-REMOVED, which stands for an account's folder in a path, and for a cell marked kept, which stands indented inside try/except and ends with the statement that failed; run it top to bottom in one interpreter
# Usage: put mi3ch.npz (built by eeg_results_code.py) in ./.cache/ or set CS_WORKDIR; writes leakcheck/ figure + summary.
# Needs numpy, scipy, scikit-learn, mne, pyriemann, matplotlib.

# ── cell 1 · run_4wxt7y3y2j70vrmbfzwd0ge76p · succeeded ─────────────────────────────────────────────
import numpy as np, os, re, time, warnings, pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, StratifiedKFold
from mne.decoding import CSP
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
import mne; mne.set_log_level("ERROR"); warnings.filterwarnings("ignore")
W = os.environ.get("CS_WORKDIR", ".")
d = np.load(W + "/.cache/mi3ch.npz", allow_pickle=False)
subs = sorted({int(re.match(r"s(\d+)_", k).group(1)) for k in d.files})
sos = butter(4, [8, 30], btype="bandpass", fs=160, output="sos")
class LogBP:
    def fit(self, X, y=None): return self
    def transform(self, X):
        spec = np.abs(np.fft.rfft(X * np.hanning(X.shape[-1]), axis=-1))**2
        f = np.fft.rfftfreq(X.shape[-1], 1/160)
        return np.concatenate([np.log(spec[..., (f>=a)&(f<b)].mean(-1)+1e-30) for a,b in ((8,13),(13,30))], axis=-1)
    def get_params(self, deep=True): return {}
    def set_params(self, **k): return self
DEC = {"band power + LDA": lambda: make_pipeline(LogBP(), StandardScaler(), LDA(solver="lsqr", shrinkage="auto")),
       "CSP + LDA": lambda: make_pipeline(CSP(n_components=3, log=True, reg="ledoit_wolf"), LDA(solver="lsqr", shrinkage="auto")),
       "Riemannian tangent space": lambda: make_pipeline(Covariances("oas"), TangentSpace(), LogisticRegression(max_iter=1000))}
STEPS = {"75%": 40, "50%": 80, "0%": 160}; WIN = 160
rng = np.random.default_rng(0)
def acc(make, X, y, tr, te):
    m = make().fit(X[tr], y[tr]); return float((m.predict(X[te]) == y[te]).mean())
rows = []; t0 = time.time()
for si, s in enumerate(subs):
    T = np.concatenate([d[f"s{s}_r{r}_X"] for r in range(3)]) * 1e6
    yT = np.concatenate([d[f"s{s}_r{r}_y"] for r in range(3)])
    T = sosfiltfilt(sos, T, axis=-1)
    yS = rng.permutation(yT)  # trial-level shuffled labels
    for ov, step in STEPS.items():
        starts = range(0, T.shape[-1] - WIN + 1, step)
        X = np.stack([T[:, :, a:a+WIN] for a in starts], 1).reshape(-1, T.shape[1], WIN)
        trial = np.repeat(np.arange(len(T)), len(starts))
        for lab, yy in (("real", yT), ("shuffled", yS)):
            y = np.repeat(yy, len(starts))
            for name, make in DEC.items():
                rw = np.mean([acc(make, X, y, a, b) for a, b in KFold(5, shuffle=True, random_state=0).split(X)])
                tf = []
                for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(np.arange(len(T)), yy):
                    tf.append(acc(make, X, y, np.where(np.isin(trial, a))[0], np.where(np.isin(trial, b))[0]))
                rows.append(dict(person=si+1, overlap=ov, labels=lab, decoder=name, random_windows=rw, whole_trials=float(np.mean(tf))))
    if si % 10 == 0: print(si, f"{time.time()-t0:.0f}s", flush=True)
df = pd.DataFrame(rows); df.to_csv(W + "/.cache/leakcheck_decoders_overlap.csv", index=False)
df["gap"] = df.random_windows - df.whole_trials
print(df.groupby(["labels","decoder","overlap"])[["random_windows","whole_trials","gap"]].mean().round(3).to_string())

# ── cell 2 · run_8zgxg1h4fe5rb3q95gww4vd8d7 · succeeded ─────────────────────────────────────────────
import numpy as np, os, re, time, warnings, pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, StratifiedKFold
from mne.decoding import CSP
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
import mne; mne.set_log_level("ERROR"); warnings.filterwarnings("ignore")
W = os.environ.get("CS_WORKDIR", ".")
d = np.load(W + "/.cache/mi3ch.npz", allow_pickle=False)
subs = sorted({int(re.match(r"s(\d+)_", k).group(1)) for k in d.files})
sos = butter(4, [8, 30], btype="bandpass", fs=160, output="sos")
class LogBP:
    def fit(self, X, y=None): return self
    def transform(self, X):
        spec = np.abs(np.fft.rfft(X * np.hanning(X.shape[-1]), axis=-1))**2
        f = np.fft.rfftfreq(X.shape[-1], 1/160)
        return np.concatenate([np.log(spec[..., (f>=a)&(f<b)].mean(-1)+1e-30) for a,b in ((8,13),(13,30))], axis=-1)
    def get_params(self, deep=True): return {}
    def set_params(self, **k): return self
DEC = {"band power + LDA": lambda: make_pipeline(LogBP(), StandardScaler(), LDA(solver="lsqr", shrinkage="auto")),
       "CSP + LDA": lambda: make_pipeline(CSP(n_components=3, log=True, reg="ledoit_wolf"), LDA(solver="lsqr", shrinkage="auto")),
       "Riemannian tangent space": lambda: make_pipeline(Covariances("oas"), TangentSpace(), LogisticRegression(max_iter=1000))}
STEPS = {"25%": 120, "62.5%": 60, "87.5%": 20}; WIN = 160   # added to the earlier 0/50/75% run
rng = np.random.default_rng(0)   # same seed and order as the first run -> same shuffled labels per person
def acc(make, X, y, tr, te):
    m = make().fit(X[tr], y[tr]); return float((m.predict(X[te]) == y[te]).mean())
rows = []; t0 = time.time()
for si, s in enumerate(subs):
    T = np.concatenate([d[f"s{s}_r{r}_X"] for r in range(3)]) * 1e6
    yT = np.concatenate([d[f"s{s}_r{r}_y"] for r in range(3)])
    T = sosfiltfilt(sos, T, axis=-1)
    yS = rng.permutation(yT)
    for ov, step in STEPS.items():
        starts = range(0, T.shape[-1] - WIN + 1, step)
        X = np.stack([T[:, :, a:a+WIN] for a in starts], 1).reshape(-1, T.shape[1], WIN)
        trial = np.repeat(np.arange(len(T)), len(starts))
        for lab, yy in (("real", yT), ("shuffled", yS)):
            y = np.repeat(yy, len(starts))
            for name, make in DEC.items():
                rw = np.mean([acc(make, X, y, a, b) for a, b in KFold(5, shuffle=True, random_state=0).split(X)])
                tf = []
                for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(np.arange(len(T)), yy):
                    tf.append(acc(make, X, y, np.where(np.isin(trial, a))[0], np.where(np.isin(trial, b))[0]))
                rows.append(dict(person=si+1, overlap=ov, labels=lab, decoder=name, random_windows=rw, whole_trials=float(np.mean(tf))))
    if si % 10 == 0:
        print(si, f"{time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(W + "/.cache/leakcheck_decoders_overlap_extra.partial.csv", index=False)
df = pd.DataFrame(rows); df.to_csv(W + "/.cache/leakcheck_decoders_overlap_extra.csv", index=False)
df["gap"] = df.random_windows - df.whole_trials
print(df.groupby(["labels","decoder","overlap"])[["random_windows","whole_trials","gap"]].mean().round(3).to_string())

# ── cell 3 · run_1arhftspvx7gk7s1pdapd8425c · succeeded ─────────────────────────────────────────────
import os
try:  # load Claude Science's figure helpers
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import pandas as pd, numpy as np, matplotlib.pyplot as plt
W=os.environ.get("CS_WORKDIR", ".")
df=pd.concat([pd.read_csv(W+"/.cache/leakcheck_decoders_overlap.csv"),pd.read_csv(W+"/.cache/leakcheck_decoders_overlap_extra.csv")])
df["gap"]=df.random_windows-df.whole_trials
df["ov"]=df.overlap.str.rstrip('%').astype(float)
df.sort_values(["person","labels","decoder","ov"]).to_csv("leakcheck/leakcheck_overlap_per_person.csv",index=False)
g=df.groupby(["labels","decoder","ov"]).gap.agg(["mean","sem","count"]).reset_index()
g["ci"]=1.96*g["sem"]
g.to_csv("leakcheck/leakcheck_overlap_decoders_summary.csv",index=False)
print(g.round(3).to_string(index=False))
apply_figure_style(sizes=(9,8,7))
fig,axes=plt.subplots(1,2,figsize=(7.2,2.9),sharey=True)
decs=["band power + LDA","CSP + LDA","Riemannian tangent space"]
cols=["#8c8c8c","#1f6fb4","#c2571a"]; mk=["o","s","^"]
for ax,lab,title in zip(axes,["real","shuffled"],["Real labels","Shuffled labels (no brain signal)"]):
    for dname,c,m in zip(decs,cols,mk):
        s=g[(g.labels==lab)&(g.decoder==dname)]
        ax.errorbar(s.ov,s["mean"],yerr=s.ci,color=c,marker=m,ms=4.5,lw=1.5,capsize=2,label=dname)
    ax.axhline(0,color="#6B6B6B",lw=0.8,ls=":")
    ax.set_xticks([0,25,50,75,87.5]); ax.set_xticklabels(["0","25","50","75","87.5"])
    ax.set_xlabel("Window overlap (%)"); ax.set_title(title)
    ax.margins(x=0.05)
axes[0].set_ylabel("Accuracy inflation\n(random-window − whole-trial CV)")
axes[1].legend(loc="upper left",fontsize=7)
panel_letter(axes[0],"a"); panel_letter(axes[1],"b")
fig.tight_layout()
# Shows: LeakCheck: line plot, window overlap across, accuracy inflation up, three decoders, real and shuffled labels. Inflation rises from 0.005-0.014 at 0% to 0.051-0.065 (real) and 0.060-0.086 (shuffled) at 87.5%.
# Changed: added measured overlaps 25%, 62.5% and 87.5% (six points per line instead of three).
# Methods:
# 1. PhysioNet EEGMMIDB motor imagery, 105 people, channels C3/Cz/C4, runs 4/8/12, 8-30 Hz band-pass, 160 Hz.
# 2. Trials cut into 1 s windows at 0, 25, 50, 62.5, 75 and 87.5% overlap.
# 3. Per person, 5-fold CV twice: windows split at random, or whole trials kept together.
# 4. Inflation = random-window accuracy minus whole-trial accuracy; repeated with trial labels shuffled (same shuffle at every overlap).
# 5. Points: mean over 105 people; bars: 95% CI (1.96 x standard error across people).
fig.savefig("leakcheck/leakcheck_overlap_decoders.png")
check_figure(fig,"leakcheck/leakcheck_overlap_decoders.png",final_width_in=7.2,min_pt=7)
plt.close(fig)

