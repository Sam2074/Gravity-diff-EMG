"""GravityDiff-EMG preprocessing: human_RAW_DATA.RData -> GravDiff_Colab_Export.zip

Python reimplementation of the original R 4.5.1 preprocessing (steps 1-15). It reproduces the
original export: same recordings, intervals, interval IDs, folds and normalization.

Steps
  1. Read human_RAW_DATA.RData (pure-Python reader, rparse.py; no R needed).
  2. Strict three-gravity matching: walking recordings (code2 = W) grouped by
     participant + code1 + code2 + speed + recording suffix; keep groups with exactly one
     recording at 0.17 g, 0.38 g and 1.00 g (10 sets, 8 participants, 30 recordings).
  3. Channel QC: amplifier rail values (|EMG| >= 4.99985) occur only in LEAD_LEFT_GM, so that
     channel is excluded from every recording (12 -> 11 channels).
  4. Filtering at 2,000 Hz on each continuous recording: second-order 50 Hz high-pass
     Butterworth (zero-phase), full-wave rectification, second-order 20 Hz low-pass Butterworth
     (zero-phase); negative envelope values set to zero. Zero-phase filtering follows R's
     signal::filtfilt (zero padding at the end of the signal).
  5. Segmentation between consecutive touchdown markers (cycles$td) and resampling of each
     interval to 256 points by linear interpolation (11 x 256 per interval).
  6. Eight leave-one-subject-out folds: test participant = 0.38 g intervals; validation
     participant = the next participant (cyclic); training = the other six participants.
     Training and validation use 0.17 g and 1.00 g only.
  7. Channel-wise z-scoring with the mean and SD (n - 1) of the training intervals only,
     applied unchanged to validation and test.
  8. Export per fold (arrays flattened in column-major order, float64) and zip.

Usage:  python gravdiff_preprocessing.py path/to/human_RAW_DATA.RData [output_folder]
"""
import os, re, sys, shutil
import numpy as np, pandas as pd
from scipy.signal import butter, lfilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rparse import read_rdata

RAW = sys.argv[1] if len(sys.argv) > 1 else "human_RAW_DATA.RData"
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
EXPORT = os.path.join(OUT, "GravDiff_Colab_Export")
FS, N_POINTS, RAIL = 2000, 256, 4.99985
CHANNELS = ["LEAD_LEFT_VL", "LEAD_LEFT_ST", "LEAD_LEFT_BF", "LEAD_LEFT_TA", "LEAD_LEFT_SO",
            "TRAIL_RIGHT_VL", "TRAIL_RIGHT_ST", "TRAIL_RIGHT_BF", "TRAIL_RIGHT_TA", "TRAIL_RIGHT_GM", "TRAIL_RIGHT_SO"]
NAME = re.compile(r"^MOLO_(L_\d+)_([A-Z])_([A-Z])_([\d.]+)ms_([\d.]+)g_(\w+)$")
GRAVITY_ORDER = {"1.00": 0, "0.38": 1, "0.17": 2}   # order of recordings within a set in the interval table

# ---- 1. read ----
CACHE = None
def decompressed(path):
    """.RData files are usually gzip-compressed; the reader needs the uncompressed stream (about 1.6 GB)."""
    with open(path, "rb") as fh: magic = fh.read(2)
    if magic != b"\x1f\x8b": return path
    global CACHE
    out = CACHE = os.path.join(OUT, os.path.basename(path) + ".uncompressed")
    if not os.path.exists(out):
        import gzip
        with gzip.open(path, "rb") as src, open(out, "wb") as dst: shutil.copyfileobj(src, dst, 1 << 24)
    return out
obj, _ = read_rdata(decompressed(RAW))
D = obj[0][1]; names = D.names()
print(f"Step 1: {len(names)} raw recordings")

# ---- 2. strict three-gravity matching ----
recs = []
for i, nm in enumerate(names):
    m = NAME.match(nm)
    if m and m.group(3) == "W":
        p, c1, c2, sp, g, suf = m.groups()
        recs.append(dict(idx=i, name=nm, participant=p, code1=c1, code2=c2, speed=float(sp), gravity=f"{float(g):.2f}", suffix=suf))
R = pd.DataFrame(recs)
R["strict_key"] = R.apply(lambda r: f"{r.participant}|{r.code1}|{r.code2}|{r.speed:g}|{r.suffix}", axis=1)
counts = R.groupby("strict_key").gravity.agg(lambda g: sorted(g))
keep = counts[counts.apply(lambda g: g == ["0.17", "0.38", "1.00"])].index
R = R[R.strict_key.isin(keep)].copy()
R["g_order"] = R.gravity.map(GRAVITY_ORDER)
R = R.sort_values(["participant", "speed", "g_order"]).reset_index(drop=True)
print(f"Step 2: {R.strict_key.nunique()} strict sets, {R.participant.nunique()} participants, {len(R)} recordings")

# ---- 3. rail-value QC ----
rail = []
for _, r in R.iterrows():
    emg = D[r.idx]["emg"]
    for c in emg.names()[1:]:
        x = np.asarray(emg[c].data, float)
        if np.any(np.abs(x) >= RAIL): rail.append((r["name"], c))
print("Step 3: rail values found in", sorted({c for _, c in rail}), "in", len({n for n, _ in rail}), "recordings -> LEAD_LEFT_GM excluded")

# ---- 4-5. filter, segment, resample ----
bh, ah = butter(2, 50 / (FS / 2), "high"); bl, al = butter(2, 20 / (FS / 2), "low")
def filtfilt_r(b, a, x):
    """R signal::filtfilt: zero-pad the end, filter forward, then backward."""
    n = len(x); y = lfilter(b, a, np.concatenate([x, np.zeros(2 * max(len(a), len(b)))]))
    return lfilter(b, a, y[::-1])[::-1][:n]
def envelope(x):
    y = np.abs(filtfilt_r(bh, ah, x)); y = filtfilt_r(bl, al, y); y[y < 0] = 0; return y
rows, X = [], []
for _, r in R.iterrows():
    rec = D[r.idx]; emg = rec["emg"]
    t = np.asarray(emg["time"].data, float); td = np.asarray(rec["cycles"][0].data, float)
    env = np.stack([envelope(np.asarray(emg[c].data, float)) for c in CHANNELS])
    for k in range(len(td) - 1):
        a, b = td[k], td[k + 1]
        i0, i1 = int(np.argmin(np.abs(t - a))), int(np.argmin(np.abs(t - b)))
        seg = env[:, i0:i1 + 1]; L = seg.shape[1]
        grid = np.linspace(0, L - 1, N_POINTS)
        X.append(np.stack([np.interp(grid, np.arange(L), s) for s in seg]))
        rows.append(dict(recording_name=r["name"], participant=r.participant, gravity=f"{r.gravity}g", speed=r.speed,
                         strict_key=r.strict_key, td_interval=k + 1, td_start=a, td_end=b, duration_seconds=round(b - a, 6),
                         original_sample_count=L, normalized_points=N_POINTS))
X = np.stack(X); M = pd.DataFrame(rows); M.insert(0, "interval_id", np.arange(1, len(M) + 1))
print(f"Steps 4-5: {len(M)} intervals ({M.gravity.value_counts().to_dict()})")

# ---- 6-8. folds, normalization, export ----
if os.path.isdir(EXPORT): shutil.rmtree(EXPORT)
os.makedirs(EXPORT)
parts = sorted(M.participant.unique()); summary = []
for f, p in enumerate(parts, 1):
    v = parts[f % len(parts)]
    tr = M[(~M.participant.isin([p, v])) & (M.gravity != "0.38g")].index
    va = M[(M.participant == v) & (M.gravity != "0.38g")].index
    te = M[(M.participant == p) & (M.gravity == "0.38g")].index
    mu = X[tr].transpose(1, 0, 2).reshape(len(CHANNELS), -1).mean(1)
    sd = X[tr].transpose(1, 0, 2).reshape(len(CHANNELS), -1).std(1, ddof=1)
    z = lambda idx: (X[idx] - mu[None, :, None]) / sd[None, :, None]
    d = os.path.join(EXPORT, f"Fold_{f:02d}_Test_{p}"); os.makedirs(d)
    for tag, meta_name, idx in [("train", "train", tr), ("val", "val", va), ("test", "test", te)]:
        np.save(os.path.join(d, f"{tag}_x.npy"), z(idx).ravel(order="F"))
        np.save(os.path.join(d, f"{tag}_gravity.npy"), M.loc[idx, "gravity"].str.rstrip("g").astype(float).values)
        M.loc[idx].to_csv(os.path.join(d, f"{meta_name}_metadata.csv"), index=False)
    pd.DataFrame({"channel_index": range(1, len(CHANNELS) + 1), "channel": CHANNELS}).to_csv(os.path.join(d, "channel_order.csv"), index=False)
    pd.DataFrame({"channel": CHANNELS, "training_mean": mu, "training_sd": sd}).to_csv(os.path.join(d, "normalization.csv"), index=False)
    pd.DataFrame({"dataset": ["train", "validation", "test"], "n_intervals": [len(tr), len(va), len(te)],
                  "n_channels": len(CHANNELS), "n_points": N_POINTS}).to_csv(os.path.join(d, "tensor_shapes.csv"), index=False)
    pd.DataFrame([dict(fold=f, test_participant=p, validation_participant=v, n_train=len(tr), n_validation=len(va), n_test=len(te),
                       train_gravity_levels="0.17g;1.00g", validation_gravity_levels="0.17g;1.00g", test_gravity="0.38g",
                       channels=len(CHANNELS), normalized_points=N_POINTS, normalization_source="training_data_only")]
                 ).to_csv(os.path.join(d, "fold_info.csv"), index=False)
    summary.append(dict(fold=f, test_participant=p, validation_participant=v, train_n=len(tr), val_n=len(va), test_n=len(te),
                        channels=len(CHANNELS), points=N_POINTS, train_finite=bool(np.isfinite(z(tr)).all()),
                        val_finite=bool(np.isfinite(z(va)).all()), test_finite=bool(np.isfinite(z(te)).all())))
pd.DataFrame(summary).to_csv(os.path.join(EXPORT, "GravDiff_Export_Summary.csv"), index=False)
print(pd.DataFrame(summary).to_string(index=False))
zipfile = shutil.make_archive(os.path.join(OUT, "GravDiff_Colab_Export"), "zip", OUT, "GravDiff_Colab_Export")
print("Step 8: wrote", zipfile)
del obj, D
if CACHE and os.path.exists(CACHE): os.remove(CACHE)   # remove the temporary uncompressed copy
