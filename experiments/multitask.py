"""LeakCheck across public EEG tasks: random-window vs whole-trial CV inflation, real and shuffled labels."""
import os, glob, sys, json, warnings, numpy as np, mne
from scipy.signal import butter, sosfiltfilt, resample_poly
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from multiprocessing import Pool
mne.set_log_level("ERROR"); warnings.filterwarnings("ignore")
C = os.environ.get("LEAKCHECK_CACHE", os.path.expanduser("~/.cache/leakcheck")) + "/"
FS = 128

class LogBP:
    def fit(self, X, y=None): return self
    def transform(self, X):
        spec = np.abs(np.fft.rfft(X * np.hanning(X.shape[-1]), axis=-1)) ** 2
        f = np.fft.rfftfreq(X.shape[-1], 1 / FS)
        return np.concatenate([np.log(spec[..., (f >= a) & (f < b)].mean(-1) + 1e-30)
                               for a, b in ((1, 4), (4, 8), (8, 13), (13, 20), (20, 30))], axis=-1)
    def get_params(self, deep=True): return {}
    def set_params(self, **k): return self

DEC = {"band power + LDA": lambda: make_pipeline(LogBP(), StandardScaler(), LDA(solver="lsqr", shrinkage="auto")),
       "Riemannian": lambda: make_pipeline(Covariances("oas"), TangentSpace(), LogisticRegression(max_iter=1000))}
OVERLAPS = {"0%": 1.0, "50%": 0.5, "87.5%": 0.125}

def filt(x, sf, lo=1, hi=40):
    sos = butter(4, [lo, min(hi, sf / 2 - 1)], btype="band", fs=sf, output="sos")
    x = sosfiltfilt(sos, x, axis=-1)
    return resample_poly(x, FS, int(round(sf)), axis=-1) if int(round(sf)) != FS else x

# ---------- loaders: each returns list of (person_id, trials (n,ch,T) at FS, labels) ----------
def mmi(runs, picks, label_map, tmin=0.5, tmax=4.0, n=None):
    out = []
    subs = sorted({int(f.split("/")[-1][1:4]) for f in glob.glob(C + "eegmmidb/S*R*.edf")})[:n]
    for s in subs:
        Xs, ys = [], []
        for r in runs:
            raw = mne.io.read_raw_edf(C + f"eegmmidb/S{s:03d}R{r:02d}.edf", preload=True)
            mne.datasets.eegbci.standardize(raw); raw.pick(picks)
            x = filt(raw.get_data() * 1e6, raw.info["sfreq"])
            for on, d in zip(raw.annotations.onset, raw.annotations.description):
                if d in label_map:
                    a = int((on + tmin) * FS); b = a + int((tmax - tmin) * FS)
                    if b <= x.shape[1]: Xs.append(x[:, a:b]); ys.append(label_map[d])
        if len(set(ys)) == 2: out.append((s, np.stack(Xs), np.array(ys)))
    return out

def blocks(x, L):
    return [x[:, i * L:(i + 1) * L] for i in range(x.shape[1] // L)]

def mmi_eyes(n=None):
    out = []; L = 4 * FS
    subs = sorted({int(f.split("/")[-1][1:4]) for f in glob.glob(C + "eegmmidb/S*R01.edf")})[:n]
    for s in subs:
        Xs, ys = [], []
        for r, lab in ((1, 0), (2, 1)):
            raw = mne.io.read_raw_edf(C + f"eegmmidb/S{s:03d}R{r:02d}.edf", preload=True)
            mne.datasets.eegbci.standardize(raw); raw.pick(["O1", "Oz", "O2", "Pz"])
            b = blocks(filt(raw.get_data() * 1e6, raw.info["sfreq"]), L); Xs += b; ys += [lab] * len(b)
        out.append((s, np.stack(Xs), np.array(ys)))
    return out

def eegmat():
    out = []; L = 4 * FS
    for s in range(36):
        Xs, ys = [], []
        for k, lab in ((1, 0), (2, 1)):
            raw = mne.io.read_raw_edf(C + f"eegmat/Subject{s:02d}_{k}.edf", preload=True)
            raw.pick([c for c in raw.ch_names if c.startswith("EEG") and "A2-A1" not in c])
            x = raw.get_data() * 1e6
            if lab == 0: x = x[:, -60 * int(raw.info["sfreq"]):]   # last 60 s of rest, to balance the 60 s task
            b = blocks(filt(x, raw.info["sfreq"]), L); Xs += b; ys += [lab] * len(b)
        out.append((s, np.stack(Xs), np.array(ys)))
    return out

def sleep(n_per=60):
    out = []; rng = np.random.default_rng(0)
    for psg in sorted(glob.glob(C + "sleepedf/SC4*1E0-PSG.edf")):   # first night of each person
        hyp = glob.glob(psg[:-10].replace("E0", "") + "*Hypnogram.edf") or glob.glob(psg.split("E0")[0][:-1] + "1*Hypnogram.edf")
        hyp = [h for h in glob.glob(C + "sleepedf/" + os.path.basename(psg)[:7] + "*Hypnogram.edf")]
        if not hyp: continue
        raw = mne.io.read_raw_edf(psg, preload=True); raw.pick(["EEG Fpz-Cz", "EEG Pz-Oz"])
        x = filt(raw.get_data() * 1e6, raw.info["sfreq"], 0.5, 30)
        ann = mne.read_annotations(hyp[0]); ep = {"Sleep stage 2": 0, "Sleep stage R": 1}
        Xs = {0: [], 1: []}
        for on, du, d in zip(ann.onset, ann.duration, ann.description):
            if d in ep:
                for k in range(int(du // 30)):
                    a = int((on + 30 * k) * FS); b = a + 30 * FS
                    if b <= x.shape[1]: Xs[ep[d]].append(x[:, a:b])
        if min(len(Xs[0]), len(Xs[1])) < 20: continue
        m = min(n_per, len(Xs[0]), len(Xs[1]))
        X = np.stack([Xs[0][i] for i in rng.choice(len(Xs[0]), m, False)] + [Xs[1][i] for i in rng.choice(len(Xs[1]), m, False)])
        out.append((os.path.basename(psg)[:6], X, np.array([0] * m + [1] * m)))
    return out

TASKS = {
    "EEGMMIDB executed left/right fist": (lambda: mmi((3, 7, 11), ["C3", "Cz", "C4"], {"T1": 0, "T2": 1}), 1.0),
    "EEGMMIDB imagined fists/feet": (lambda: mmi((6, 10, 14), ["C3", "Cz", "C4"], {"T1": 0, "T2": 1}), 1.0),
    "EEGMMIDB executed fists/feet": (lambda: mmi((5, 9, 13), ["C3", "Cz", "C4"], {"T1": 0, "T2": 1}), 1.0),
    "EEGMMIDB eyes open/closed": (lambda: mmi_eyes(), 1.0),
    "EEGMAT rest/mental arithmetic": (lambda: eegmat(), 1.0),
    "Sleep-EDF N2/REM": (lambda: sleep(), 2.0),
}

def acc(make, X, y, tr, te):
    m = make().fit(X[tr], y[tr]); return float((m.predict(X[te]) == y[te]).mean())

def person(args):
    pid, T, yT, win_s, seed = args
    rng = np.random.default_rng(seed); yS = rng.permutation(yT); W = int(win_s * FS); rows = []
    for ov, frac in OVERLAPS.items():
        step = max(1, int(W * frac)); starts = range(0, T.shape[-1] - W + 1, step)
        X = np.stack([T[:, :, a:a + W] for a in starts], 1).reshape(-1, T.shape[1], W)
        trial = np.repeat(np.arange(len(T)), len(starts))
        for lab, yy in (("real", yT), ("shuffled", yS)):
            y = np.repeat(yy, len(starts))
            for name, make in DEC.items():
                try:
                    rw = np.mean([acc(make, X, y, a, b) for a, b in KFold(5, shuffle=True, random_state=0).split(X)])
                    tf = [acc(make, X, y, np.where(np.isin(trial, a))[0], np.where(np.isin(trial, b))[0])
                          for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(np.arange(len(T)), yy)]
                    rows.append(dict(person=str(pid), overlap=ov, labels=lab, decoder=name, random_windows=rw, whole_trials=float(np.mean(tf))))
                except Exception as e:
                    rows.append(dict(person=str(pid), overlap=ov, labels=lab, decoder=name, error=str(e)[:80]))
    return rows

if __name__ == "__main__":
    import pandas as pd
    only = sys.argv[1:] or list(TASKS)
    for task in only:
        load, win = TASKS[task]
        data = load(); print(task, len(data), "people", flush=True)
        with Pool(3) as p:
            res = p.map(person, [(pid, T, y, win, i) for i, (pid, T, y) in enumerate(data)])
        df = pd.DataFrame([r for rr in res for r in rr]); df["task"] = task
        df.to_csv(C + "leakmulti_" + task.replace(" ", "_").replace("/", "-") + ".csv", index=False)
        d = df.dropna(subset=["random_windows"]); d = d.assign(gap=d.random_windows - d.whole_trials)
        print(d.groupby(["labels", "decoder", "overlap"])[["random_windows", "whole_trials", "gap"]].mean().round(3).to_string(), flush=True)
