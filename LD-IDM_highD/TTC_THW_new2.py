"""
Multi-model behavioural comparison: THW / TTC distributions, summary table, tests.

Deliverables ("three-piece set" a reviewer asks for)
    1. ccdf_compare.png    - (a) THW CCDF measured vs models, (b) TTC CCDF of the
                             models, (c) TTC detail 0-6 s. The measured TTC curve is
                             deliberately NOT overlaid: on these recordings it is
                             degenerate (>=95% censored), so the overlay is a flat
                             line that suggests a false conclusion.
    2. hist_compare.png    - THW histogram + TTC conflict-exposure bars
    3. behavior_comparison.xlsx - comparison table + CCDF curves + per-pair metrics
                                  + the worst frames, for traceability

Methodological fixes vs. the first version
    A. TTC is defined on EVERY frame, with the standard censoring convention:
         gap <= 0                     -> frame excluded (GAP_EXCLUDE_CONTACT), counted
                                         in its own block: THW / TTC are undefined
                                         inside the leader's body
         v_follower > v_leader + eps  -> TTC = gap / dv
         otherwise (not closing in)   -> TTC = +inf  (never collides; kept as a true
                                         value, the axis is simply cut at TTC_CAP)
       The previous version dropped non-closing frames as NaN, which (i) biased
       the distribution towards dangerous values and (ii) made the denominators
       of "TTC < 3 s" inconsistent between models.
    B. Equivalence testing is done on the POOLED distribution with a cluster
       bootstrap over following pairs, so the test, the table and the figure all
       refer to the same quantity. Per-pair Wilcoxon is kept as a secondary check.
    C. Harsh braking uses a fixed threshold (-3 m/s^2); if the measured data
       contains no such event the metric has no power, so an automatic
       percentile-based threshold is reported next to it.
    D. The THW panels keep the 0-1 range and the zoom is a separate panel, so no
       panel hides part of the distribution without saying so.
    E. TTC is reported model-side: a 1.0 m/s closing-speed dead band, the critical
       level (<1.5 s), the high-risk share (<3 s) with a no-dead-band sensitivity
       column, and the cross-pair median so that a few pathological pairs cannot
       masquerade as a systematic bias.
    G. The gap is the dataset's own `dhw` column (GAP_MODE="dhw"), used on exactly
       the same convention for the measured data and for the models, so no length
       convention (leader vs follower length) can leak into THW / TTC. The
       coordinate-based gap is still computed and printed once by CHECK_GAP, and
       GAP_MODE="coord" switches back to it if a model file has no dhw column.
    F. ONLY THE FOLLOWER IS SCORED. THW / TTC / acceleration are computed on
       'role == "FV"' rows only, for the measured data and for every model, so a
       pair cannot enter the pooled distribution twice. The leader of a model is
       read from THAT model's own LV rows, i.e. every gap is built inside one
       spreadsheet (MODEL_SIDE_LEADER=True, default):
           gap_model = x_LV(model) - x_FV(model) - L_LV(model)
       A file without LV rows falls back to the measured leader on the same frames
       and prints a warning. BM_MODEL_LEADER=0 restores the old mixed behaviour
       (simulated follower vs recorded leader).

Gap definition (identical formula on both sides, each side inside one file)
    gap = x_leader - x_follower - length_leader      (bumper-to-bumper, default)
    measured data: x_LV(recorded) - x_FV(recorded) - L_LV(recorded)
    each model  : x_LV(model file) - x_FV(model file) - L_LV(model file)
    x is the front-bumper position in HighD, so the leader's body starts one
    leader length behind its own front bumper. GAP_MODE="dhw" falls back to the
    dataset's dhw column, which on these recordings equals
    x_leader - x_follower - length_follower and is therefore NOT used by default.
    'width' holds the vehicle LENGTH in this dataset. Never mix the measured
    'dhw' column with coordinate-based gaps; CHECK_GAP prints the discrepancy.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wilcoxon

# ============================== CONFIG ==============================
REC_ID = os.environ.get("BM_REC", "data13")           # data01 / data13
DATA_DIR = os.environ.get("BM_DATADIR", "data")
MODEL_DIR = os.environ.get(
    "BM_MODELDIR", "ablation_study_{}_TTC_THW_allModels".format(REC_ID)
)
REAL_PATH = os.environ.get(
    "BM_REAL", os.path.join(DATA_DIR, "sensitivity_analysis_{}.xlsx".format(REC_ID))
)

_DEFAULT_MODEL_FILES = {
    "LD-IDM": "LD-IDM.xlsx",
    "IDM": "IDM_simulation_dataset.xlsx",
    "Dynamic IDM": "Dynamic_IDM_simulation_dataset.xlsx",
    "Centroid-guided IDM": "Centroid-guided_IDM_simulation_dataset.xlsx",
}
if os.environ.get("BM_MODELS_JSON"):
    MODELS = json.loads(os.environ["BM_MODELS_JSON"])
else:
    MODELS = {
        k: os.path.join(MODEL_DIR, v) for k, v in _DEFAULT_MODEL_FILES.items()
    }

OUT_DIR = os.environ.get("BM_OUTDIR", MODEL_DIR)
# OUT_XLSX = os.path.join(OUT_DIR, "behavior_comparison.xlsx")
# OUT_FIG_CCDF = os.path.join(OUT_DIR, "ccdf_compare.png")
# OUT_FIG_HIST = os.path.join(OUT_DIR, "hist_compare.png")
# with D= in filename
OUT_XLSX = os.path.join(OUT_DIR, "behavior_comparison_D.xlsx")
OUT_FIG_CCDF = os.path.join(OUT_DIR, "ccdf_compare_D.png")
OUT_FIG_HIST = os.path.join(OUT_DIR, "hist_compare_D.png")

# ---- metric definitions ----
# TTC_CAP = 10.0
TTC_CAP = 120.0          # right edge of the TTC axis [s]. With TTC_KEEP_TRUE the data
                        # itself is NOT stamped with this value: a frame that never
                        # collides keeps TTC = inf and a genuine 34 s stays 34 s.
TTC_KEEP_TRUE = os.environ.get("BM_TTC_TRUE", "1").lower() not in ("0", "false", "no")
                        # True  -> keep the true TTC (inf when the follower is not
                        #          closing in). The CCDF inside [0, TTC_CAP) is identical
                        #          either way, only the plotted axis is cut short.
                        # False -> old behaviour: inf and 34 s both became 10 s.
# TTC_DV_MIN = 1.0
TTC_DV_MIN = 0        # closing-speed dead band [m/s]. Below it gap/dv is not a
                        # meaningful collision time (it diverges), and a 0.05 m/s
                        # velocity error would already give a 600 s TTC.
# GAP_MODE = os.environ.get("BM_GAP", "dhw").lower()
GAP_MODE = os.environ.get("BM_GAP", "leader").lower()
                        # "leader" -> gap = x_leader - x_follower - L_leader
                        #             (bumper-to-bumper, computed from coordinates;
                        #              this is the physically correct definition)
                        # "coord"  -> alias of "leader", kept for old command lines
                        # "dhw"    -> legacy: gap IS the dataset's dhw column, which
                        #             on these recordings is x_leader - x_follower -
                        #             L_follower (i.e. it subtracts the FOLLOWER
                        #             length, not the leader one) -> not used by default
GAP_CONTACT = 0.05      # signed gap below this = bumper contact [m]
# GAP_EXCLUDE_CONTACT = os.environ.get("BM_EXCL_CONTACT", "1").lower() not in ("0", "false", "no")  #gap>0才参与计算
GAP_EXCLUDE_CONTACT = os.environ.get("BM_EXCL_CONTACT", "1").lower() not in ("0", "false", "no")
                        # True  -> frames with gap <= 0 (the follower is inside the
                        #          leader) are removed from the THW / TTC statistics and
                        #          counted separately. THW / TTC are undefined there and
                        #          a single overlap frame would otherwise pin TTC to 0
                        #          and dominate the "< 1.5 s / < 3 s" shares.
MODEL_SIDE_LEADER = os.environ.get("BM_MODEL_LEADER", "1").lower() not in ("0", "false", "no")
                        # True  -> every model's gap is built from THAT model's own
                        #          file: gap = x_LV - x_FV - L_LV, with both rows read
                        #          from the same spreadsheet. The leader is no longer
                        #          borrowed from the measured data.
                        # False -> legacy: measured leader x / v on the same frames.
TTC_ALERT = 1.0         # frames below this are dumped for diagnosis [s]
WORST_TOPN = 12         # how many worst frames to print / export
TTC_TH0 = 1.5           # critical conflict level [s]
# TTC_TH1 = 3.0           # high-risk conflict level [s]
# TTC_TH2 = 6.0           # moderate-risk conflict level [s]
TTC_TH1 = 6.0           # high-risk conflict level [s]
TTC_TH2 = 10.0           # moderate-risk conflict level [s]
TTC_SHOW_MEASURED = True   # do not overlay the measured TTC curve: it is degenerate
                            # on these recordings (>=95% censored), so the overlay is a
                            # flat line that suggests "the model is unsafe" for purely
                            # bookkeeping reasons. TTC is reported model-side instead.
INSET_ZOOM = True       # add a zoomed inset on the TTC panel
INSET_XMAX = 30.0       # right edge of the zoomed inset [s] (clipped to TTC_CAP)

THW_THRESHOLDS = (1.0, 1.5, 2.0)   # vertical guides on the THW panel [s]
V_MIN_THW = 0.5         # THW undefined below this speed [m/s]
REAL_LABEL = "RealTrajectory"   # label of the recorded trajectories in tables / figures
MIN_PAIR_FRAMES = 30    # skip following pairs shorter than this

A_BRAKE = -3.0          # harsh-braking threshold [m/s^2]
A_BRAKE_PCT = 5.0       # fallback threshold: 5th percentile of measured accel
LEG_Y_TTC = 0.6       # vertical anchor of the panel-(b) legend (0.70 = old)
HIST_FIGSIZE = (10.8, 3.8)       # whole figure [in] (was 11.2 x 3.9)
HIST_WIDTH_RATIO = (1.25, 1.0)  # panel (a) : panel (b) width
HIST_W_PAD = 2.0                # horizontal gap between the two panels [in]
HIST_BAR_W = 0.35               # bar width within one model group (was 0.2)
HIST_BAR_GAP = 0.015            # gap between the two bars of a group

# ---- statistics ----
TOL_THW_MED = 0.5       # equivalence margin for the THW median [s]
TOL_TTC_P5 = 0.5        # informational margin for the TTC 5th percentile [s]
BOOT_N = 1000           # cluster-bootstrap resamples over following pairs
BOOT_SEED = 0
ALPHA_CI = 0.90         # two one-sided tests at 5%  ->  90% CI

CCDF_BIN = 0.1          # grid of the exported CCDF tables
TTC_DRAW_STEP = 0.02    # finer grid used only when drawing the TTC panel

# ---- output switches ----
FIG_FULLSCALE = True    # keep both panels on 0-1
INSET_ZOOM = True       # add a zoomed inset on the TTC panel
MAKE_HIST = True        # also write hist_compare.png
CHECK_GAP = True        # print gap-vs-dhw discrepancy once
# ====================================================================


# ------------------------------ helpers ------------------------------
def _div(num, den):
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    out = np.full(num.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > 1e-9)
    out[ok] = num[ok] / den[ok]
    return out


def calc_thw(gap, v):
    """Time headway [s]; undefined at standstill."""
    thw = _div(gap, v)
    bad = (np.asarray(v) < V_MIN_THW) | ~np.isfinite(thw) | (thw <= 0)
    thw[bad] = np.nan
    return thw


def gap_sign(real):
    """Detect the orientation of the longitudinal axis once for the whole recording.

    gap must be taken as (leader rear bumper) - (follower front bumper). If the
    stored x grows in the opposite direction the median of that quantity is
    negative, and taking np.abs() would silently turn every real overlap into a
    small positive gap. The sign is therefore estimated from the data and printed.
    """
    vals = []
    for r in real.values():
        vals.append(r["x_lv"] - r["x_fv"] - r["L_lv"])
    if not vals:
        return 1.0, np.nan
    v = np.concatenate([x[np.isfinite(x)] for x in vals]) if vals else np.array([])
    if not v.size:
        return 1.0, np.nan
    med = float(np.median(v))
    sign = -1.0 if med < 0 else 1.0
    print("[check] signed gap median = {:.2f} m -> axis orientation {} "
          "(gap = {}(x_leader - x_follower - L_leader))".format(
              med, "reversed, sign flipped" if sign < 0 else "as stored",
              "-" if sign < 0 else ""))
    return sign, med


def calc_ttc(gap, v_ego, v_lead, cap=TTC_CAP, dv_min=None, keep_true=False):
    """Time-to-collision [s] with the standard censoring convention.

    Every frame gets a value, so the denominator of any percentage is the
    number of frames, not "the frames that happened to be closing in".
    `dv_min` is the closing-speed dead band: a relative speed smaller than the
    measurement noise does not define a collision time, it only amplifies noise.
    """
    dv_min = TTC_DV_MIN if dv_min is None else dv_min
    gap = np.asarray(gap, dtype=np.float64)
    dv = np.asarray(v_ego, dtype=np.float64) - np.asarray(v_lead, dtype=np.float64)
    ttc = np.full(gap.shape, np.nan, dtype=np.float64)

    ok = np.isfinite(gap) & np.isfinite(dv)
    contact = ok & (gap <= 0.0)
    ttc[contact] = 0.0

    pos = ok & (gap > 0.0)
    closing = pos & (dv > max(1e-6, dv_min))
    ttc[closing] = gap[closing] / dv[closing]
    if keep_true:
        # the follower is not closing in, so the collision never happens: the value
        # is +inf, not an invented 10 s. A genuine 34 s also stays 34 s.
        ttc[pos & ~closing] = np.inf
    else:
        ttc[pos & ~closing] = cap      # not closing in -> no conflict in horizon
        ttc = np.minimum(ttc, cap)
    ttc[~ok] = np.nan
    return ttc


def _finite(x):
    x = np.asarray(x, dtype=np.float64)
    return x[np.isfinite(x)]


def _obs(x):
    """Observations, keeping +inf: an infinite TTC is data, not a missing value.

    _finite() drops inf, which is right for percentiles (min / P5 / mean) but wrong
    for shares and for the CCDF, where inf simply means "TTC > x for every finite x".
    """
    x = np.asarray(x, dtype=np.float64)
    return x[~np.isnan(x)]


def _cat_obs(list_of_arrays):
    """Concatenate keeping +inf (used for the TTC pool, where inf is an observation)."""
    arrays = [_obs(a) for a in list_of_arrays]
    arrays = [a for a in arrays if a.size]
    return np.concatenate(arrays) if arrays else np.array([], dtype=np.float64)


def _cat(list_of_arrays):
    arrays = [_finite(a) for a in list_of_arrays]
    arrays = [a for a in arrays if a.size]
    return np.concatenate(arrays) if arrays else np.array([], dtype=np.float64)


def nstat(arr, func):
    arr = _finite(arr)
    return float(func(arr)) if arr.size else np.nan


def pct_lt(arr, th):
    arr = _obs(arr)
    return float(np.mean(arr < th) * 100.0) if arr.size else np.nan


def pct_censored(arr, cap=TTC_CAP, tol=1e-6):
    arr = _obs(arr)
    return float(np.mean(arr >= cap - tol) * 100.0) if arr.size else np.nan


def count_episodes(arr, th):
    """Number of contiguous conflict episodes (runs of consecutive frames)."""
    a = np.asarray(arr, dtype=np.float64)
    m = np.isfinite(a) & (a < th)
    if m.size == 0:
        return 0
    return int(np.sum(m & np.r_[True, ~m[:-1]]))


def ccdf(x, cap, step=CCDF_BIN, drop_cap=True):
    """Complementary CDF on [0, cap).

    The last grid point is kept strictly below the cap: with censoring, the point
    at exactly `cap` would always evaluate to zero and draw a spurious vertical
    cliff on the right edge of the panel.
    """
    x = _obs(x)          # inf is kept: it means "TTC > x for every finite x"
    stop = cap - step * 0.5 if drop_cap else cap + step * 0.5
    grid = np.arange(0.0, max(stop, step), step)
    if x.size == 0:
        return grid, np.full(grid.shape, np.nan)
    return grid, np.array([np.mean(x > g) for g in grid], dtype=np.float64)


def ks_distance(a, b):
    a, b = _finite(a), _finite(b)
    if a.size < 5 or b.size < 5:
        return np.nan
    return float(ks_2samp(a, b).statistic)
# New function to calculate TTC D
def ks_ccdf_distance(a, b, cap, step=0.01):
    """max_x |S_a(x) - S_b(x)| on [0, cap); S keeps +inf, same convention as the plot."""
    a, b = _obs(a), _obs(b)
    if a.size < 5 or b.size < 5:
        return np.nan
    g = np.arange(0.0, cap, step)
    sa = np.array([np.mean(a > t) for t in g], dtype=np.float64)
    sb = np.array([np.mean(b > t) for t in g], dtype=np.float64)
    return float(np.max(np.abs(sa - sb)))


def load_real(path):
    """Load measured trajectories, keyed by (leader_id, follower_id)."""
    df = (
        pd.read_excel(path)
        .sort_values(["leader_id", "follower_id", "frame"])
        .reset_index(drop=True)
    )
    pairs = df[["leader_id", "follower_id"]].drop_duplicates().values.tolist()
    real = {}
    for lid, fid in pairs:
        p = df[(df["leader_id"] == lid) & (df["follower_id"] == fid)]
        fv = p[p["role"] == "FV"].sort_values("frame").drop_duplicates("frame").reset_index(drop=True)
        lv = p[p["role"] == "LV"].sort_values("frame").drop_duplicates("frame").reset_index(drop=True)
        if fv.empty or lv.empty:
            continue
        m = pd.merge(
            fv,
            lv[["frame", "x", "width", "xVelocity"]],
            on="frame",
            how="inner",
            suffixes=("", "_lv"),
        )
        if len(m) < MIN_PAIR_FRAMES:
            continue
        rec = {
            "frame": m["frame"].to_numpy(),
            "x_fv": m["x"].to_numpy(dtype=np.float64),
            "v_fv": m["xVelocity"].to_numpy(dtype=np.float64),
            "a_fv": m["xAcceleration"].to_numpy(dtype=np.float64),
            "L_fv": m["width"].to_numpy(dtype=np.float64),
            "x_lv": m["x_lv"].to_numpy(dtype=np.float64),
            "v_lv": m["xVelocity_lv"].to_numpy(dtype=np.float64),
            "L_lv": m["width_lv"].to_numpy(dtype=np.float64),
        }
        if "dhw" in m.columns:
            rec["dhw"] = m["dhw"].to_numpy(dtype=np.float64)
        real[(lid, fid)] = rec
    return real


def check_gap_convention(real):
    """Show which length convention the stored dhw column was built with.

    Three candidates are computed from the coordinates and compared with dhw:
        A. x_lead - x_foll - L_leader    <- the definition used by this script
        B. x_lead - x_foll - L_follower  <- what these files turned out to contain
        C. x_lead - x_foll               <- centre-to-centre, no length removed
    Whichever matches dhw with a median difference of ~0 identifies the generator.
    """
    cand = {"A (minus leader length)": [], "B (minus follower length)": [],
            "C (no length)": []}
    dhw_all, n = [], 0
    for r in real.values():
        if "dhw" not in r:
            continue
        xl, xf = r["x_lv"], r["x_fv"]
        dhw = np.asarray(r["dhw"], dtype=np.float64)
        cand["A (minus leader length)"].append(xl - xf - r["L_lv"])
        cand["B (minus follower length)"].append(xl - xf - r["L_fv"])
        cand["C (no length)"].append(xl - xf)
        dhw_all.append(dhw)
        n += dhw.size
    if not dhw_all:
        print("[check] dhw column not found, gap convention not verified")
        return
    dhw = np.concatenate(dhw_all)
    print("[check] gap definition used by this run: {}  "
          "(dhw column: p50 = {:.2f} m)".format(GAP_MODE, np.median(dhw)))
    for tag, arr in cand.items():
        a = np.concatenate([v[np.isfinite(v)] for v in arr if v.size])
        k = min(a.size, dhw.size)
        d = a[:k] - dhw[:k]
        print("        candidate {} : median diff vs dhw = {:+.3f} m  "
              "(p50 of the candidate itself = {:.2f} m)".format(
                  tag, float(np.median(d)), float(np.median(a))))


def metrics_for(real, sim_path=None, sign=1.0):
    """Per-pair scalars, per-pair pooled arrays and pooled aggregates.

    gap is the SIGNED bumper-to-bumper gap (negative = overlap). Overlap is not
    folded into a positive value: it is counted as contact and enters TTC as 0.
    """
    df_sim = None
    if sim_path is not None:
        df_sim = (
            pd.read_excel(sim_path)
            .sort_values(["leader_id", "follower_id", "frame"])
            .reset_index(drop=True)
        )

    if df_sim is not None and "role" in df_sim.columns:
        n_non_fv = int(np.sum(df_sim["role"].astype(str) != "FV"))
        if n_non_fv:
            print("    [fv-only] {} rows with role != 'FV' in {} are not scored as a "
                  "follower{}".format(
                      n_non_fv, os.path.basename(str(sim_path)),
                      "; its LV rows are used as this model's own leader"
                      if MODEL_SIDE_LEADER else
                      "; the leader is taken from the measured data"))

    rows, keys, thw_pairs, ttc_pairs, ttc0_pairs, acc_pairs = [], [], [], [], [], []
    dv_pairs, sgap_pairs = [], []
    ttc_cap_pairs = []
    ep3 = ep5 = 0
    n_frames = 0
    n_contact = 0
    n_gap_le0 = 0          # frames with gap <= 0, excluded from THW / TTC
    n_pairs_gap_le0 = 0    # following pairs that contain at least one such frame
    n_missing_lead = 0     # frames dropped because the model file had no LV row
    _no_lv_warned = False
    worst = []
    _gs = []
    _lead_dx = []          # max |x_lead(model) - x_lead(measured)| per pair

    for (lid, fid), r in real.items():
        if df_sim is not None:
            p = df_sim[(df_sim["leader_id"] == lid) & (df_sim["follower_id"] == fid)]
            if p.empty:
                continue
            fv = p[p["role"] == "FV"].sort_values("frame").drop_duplicates("frame")
            if fv.empty:
                continue
            cols_fv = ["frame", "x", "xVelocity", "xAcceleration"]
            if GAP_MODE == "dhw" and "dhw" in fv.columns:
                cols_fv.append("dhw")
            m = pd.merge(
                pd.DataFrame({"frame": r["frame"]}),
                fv[cols_fv],
                on="frame",
                how="inner",
            )
            # ---- the leader of a model is taken from THAT model's own file ----
            # gap = x_LV - x_FV - L_LV, both rows read from the same spreadsheet, so
            # the leader is not borrowed from the measured data. A file without LV
            # rows falls back to the measured leader and says so.
            lead_src = "measured"
            if MODEL_SIDE_LEADER:
                lv = (p[p["role"].astype(str) == "LV"]
                      .sort_values("frame").drop_duplicates("frame"))
                if lv.empty:
                    if not _no_lv_warned:
                        print("    [lead] {}: no role=='LV' rows, the leader is taken "
                              "from the measured data".format(
                                  os.path.basename(str(sim_path))))
                        _no_lv_warned = True
                else:
                    n_before = len(m)
                    lv = lv[["frame", "x", "xVelocity", "width"]].rename(
                        columns={"x": "x_lead_sim",
                                 "xVelocity": "v_lead_sim",
                                 "width": "L_lead_sim"})
                    m = pd.merge(m, lv, on="frame", how="left")
                    m = m.dropna(subset=["x_lead_sim", "v_lead_sim", "L_lead_sim"])
                    n_missing_lead += n_before - len(m)
                    lead_src = "model file"
            if len(m) < MIN_PAIR_FRAMES:
                continue
            idx = np.searchsorted(r["frame"], m["frame"].to_numpy())
            idx = np.clip(idx, 0, len(r["frame"]) - 1)
            keep = r["frame"][idx] == m["frame"].to_numpy()
            if not keep.all():
                idx = idx[keep]
                m = m.iloc[keep]
                if len(m) < MIN_PAIR_FRAMES:
                    continue
            x = m["x"].to_numpy(dtype=np.float64)
            v = m["xVelocity"].to_numpy(dtype=np.float64)
            a = m["xAcceleration"].to_numpy(dtype=np.float64)
            if lead_src == "model file":
                x_lv = m["x_lead_sim"].to_numpy(dtype=np.float64)
                v_lv = m["v_lead_sim"].to_numpy(dtype=np.float64)
                L_lv = m["L_lead_sim"].to_numpy(dtype=np.float64)
                _lead_dx.append(float(np.max(np.abs(x_lv - r["x_lv"][idx]))))
            else:
                x_lv = r["x_lv"][idx]
                v_lv = r["v_lv"][idx]
                L_lv = r["L_lv"][idx]
            dhw_sim = (m["dhw"].to_numpy(dtype=np.float64)
                       if "dhw" in cols_fv else None)
        else:
            x, v, a = r["x_fv"], r["v_fv"], r["a_fv"]
            x_lv, v_lv, L_lv = r["x_lv"], r["v_lv"], r["L_lv"]
            dhw_sim = None

        # bumper-to-bumper gap, always from coordinates:
        #   gap = x_leader - x_follower - L_leader
        # x is the front-bumper position in HighD, so the leader's body starts
        # L_leader behind its own front bumper; `sign` handles a flipped axis.
        sgap_coord = sign * (x_lv - x - L_lv)
        if GAP_MODE == "dhw":
            if df_sim is None and "dhw" in r:
                sgap = np.asarray(r["dhw"], dtype=np.float64)      # measured dhw
            elif dhw_sim is not None:
                sgap = np.asarray(dhw_sim, dtype=np.float64)       # model dhw
            else:
                raise SystemExit(
                    "GAP_MODE='dhw' but {} has no usable 'dhw' column; "
                    "run without BM_GAP (default 'leader') to use the "
                    "coordinate gap.".format(sim_path))
        else:
            sgap = sgap_coord
        gap = np.maximum(sgap, 0.0)
        n = int(gap.size)
        if n == 0:
            continue
        n_ct = int(np.sum(sgap <= GAP_CONTACT))

        # same frames, measured follower: lets every extreme value be attributed to
        # either the model or to a frame / coordinate-frame mismatch
        if df_sim is not None:
            if GAP_MODE == "dhw" and "dhw" in r:
                sgap_meas = np.asarray(r["dhw"][idx], dtype=np.float64)
            else:
                # measured-vs-measured on exactly the same frames: with the leader now
                # taken from the model file this column is what tells the two apart
                sgap_meas = sign * (r["x_lv"][idx] - r["x_fv"][idx] - r["L_lv"][idx])
        else:
            sgap_meas = sgap
        if df_sim is not None and n >= MIN_PAIR_FRAMES:
            _gs.append((float(np.median(sgap)), float(np.median(sgap_meas))))

        thw = calc_thw(gap, v)
        dv_pairs.append(v - v_lv)                       # closing speed, diagnosis only
        sgap_pairs.append(sgap)
        # ttc keeps the true value (inf = never collides); ttc_cap is the same series
        # clipped to TTC_CAP and is the one used for min / percentiles, where an inf
        # would destroy the statistic. Shares and the CCDF use the true one.
        ttc = calc_ttc(gap, v, v_lv, keep_true=TTC_KEEP_TRUE)
        ttc_cap = np.minimum(ttc, TTC_CAP)
        ttc0 = calc_ttc(gap, v, v_lv, dv_min=0.0)       # sensitivity: no dead band
        a = np.asarray(a, dtype=np.float64)

        # gap <= 0: the follower is inside the leader, THW / TTC are undefined there
        # (a clipped TTC would simply be 0). Removed from the continuous statistics,
        # counted frame-by-frame and pair-by-pair.
        bad_gap = ~np.isfinite(sgap) | (sgap <= 0.0)
        n_bad = int(np.sum(bad_gap))
        if GAP_EXCLUDE_CONTACT and n_bad:
            thw[bad_gap] = np.nan
            ttc[bad_gap] = np.nan
            ttc_cap[bad_gap] = np.nan
            ttc0[bad_gap] = np.nan

        rows.append(
            {
                "pair": "{}-{}".format(lid, fid),
                "thw_med": nstat(thw, np.median),
                "ttc_min": nstat(ttc_cap, np.min),
                "ttc3_pct": pct_lt(ttc, TTC_TH1),
                "ttc3_pct0": pct_lt(ttc0, TTC_TH1),
                "contact_pct": n_ct / n * 100.0,
                "n_gap_le0": n_bad,
                "harsh_fixed": float(np.sum(a <= A_BRAKE)),
                "n": n,
            }
        )
        n_contact += n_ct
        n_gap_le0 += n_bad
        if n_bad:
            n_pairs_gap_le0 += 1

        # diagnosis: keep the frames that actually drive TTCmin / the <3 s share
        sel = np.isfinite(ttc) & ((ttc < TTC_ALERT) | (sgap <= GAP_CONTACT))
        if np.any(sel):
            k = np.argsort(ttc[sel])[:WORST_TOPN]
            sidx = np.flatnonzero(sel)[k]
            fr = r["frame"][idx] if df_sim is not None else r["frame"]
            for j in sidx:
                worst.append({
                    "pair": "{}-{}".format(lid, fid),
                    "frame": int(fr[j]) if j < len(fr) else -1,
                    "gap_m": float(sgap[j]),
                    "gap_meas_m": float(sgap_meas[j]),
                    "dv_mps": float(v[j] - v_lv[j]),
                    "v_fv": float(v[j]),
                    "a_fv": float(a[j]),
                    "ttc_s": float(ttc[j]),
                })
        keys.append("{}-{}".format(lid, fid))
        thw_pairs.append(thw)
        ttc_pairs.append(ttc)
        ttc_cap_pairs.append(ttc_cap)
        ttc0_pairs.append(ttc0)
        acc_pairs.append(a)

        ep3 += count_episodes(ttc, TTC_TH1)
        ep5 += count_episodes(ttc, TTC_TH2)
        n_frames += n

    if df_sim is not None and _gs:
        _a = np.array([x[0] for x in _gs], dtype=float)
        _b = np.array([x[1] for x in _gs], dtype=float)
        _ms, _mm = float(np.nanmedian(_a)), float(np.nanmedian(_b))
        _warn = (np.isfinite(_ms) and np.isfinite(_mm) and abs(_mm) > 5.0
                 and (_ms < 0 or _ms > 3.0 * abs(_mm) + 20.0))
        print("    [gap] {}: median gap model {:.2f} m vs measured {:.2f} m{}".format(
            os.path.basename(str(sim_path)), _ms, _mm,
            "  <-- check the coordinate frame / units of this file" if _warn else ""))
        if _lead_dx:
            print("    [lead] gap built from the model's own LV rows; "
                  "max |x_lead(model) - x_lead(measured)| = {:.2f} m "
                  "(large = the file's leader is NOT the recorded one)".format(
                      float(np.max(_lead_dx))))
        if n_missing_lead:
            print("    [lead] {} frames dropped: the model file has no LV row "
                  "on those frames".format(n_missing_lead))

    per_pair = pd.DataFrame(rows).set_index("pair") if rows else pd.DataFrame()
    return {
        "keys": keys,
        "per_pair": per_pair,
        "thw_pairs": thw_pairs,
        "ttc_pairs": ttc_pairs,
        "ttc0_pairs": ttc0_pairs,
        "acc_pairs": acc_pairs,
        "thw": _cat(thw_pairs),
        "ttc": _cat_obs(ttc_pairs),
        "ttc_cap": _cat(ttc_cap_pairs),
        "ttc0": _cat(ttc0_pairs),
        "acc": _cat(acc_pairs),
        "ep3": ep3,
        "ep5": ep5,
        "n": n_frames,
        "n_contact": n_contact,
        "n_gap_le0": n_gap_le0,
        "n_pairs_gap_le0": n_pairs_gap_le0,
        "worst": pd.DataFrame(worst),
        "dv": _cat(dv_pairs),
        "sgap": _cat(sgap_pairs),
    }


# --------------------------- statistics ---------------------------
def _pick(keys, arrays, wanted):
    pos = {k: i for i, k in enumerate(keys)}
    return [arrays[pos[k]] for k in wanted if k in pos]


def cluster_boot_diff(base, mod, stat, n_boot=BOOT_N, seed=BOOT_SEED):
    """CI of stat(pooled model) - stat(pooled measured), resampling pairs."""
    common = [k for k in base["keys"] if k in mod["keys"]]
    if len(common) < 6:
        return np.nan, np.nan, np.nan, len(common)
    b_arr = _pick(base["keys"], base["thw_pairs"] if stat is np.median else base["ttc_pairs"], common)
    m_arr = _pick(mod["keys"], mod["thw_pairs"] if stat is np.median else mod["ttc_pairs"], common)

    rng = np.random.default_rng(seed)
    n = len(common)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        a = _cat([b_arr[j] for j in idx])
        b = _cat([m_arr[j] for j in idx])
        if a.size < 5 or b.size < 5:
            diffs[i] = np.nan
        else:
            diffs[i] = stat(b) - stat(a)
    diffs = diffs[np.isfinite(diffs)]
    if diffs.size == 0:
        return np.nan, np.nan, np.nan, n
    lo = float(np.percentile(diffs, (1 - ALPHA_CI) / 2 * 100))
    hi = float(np.percentile(diffs, (1 + ALPHA_CI) / 2 * 100))
    return float(np.mean(diffs)), lo, hi, n


def wilcoxon_p(base_vals, mod_vals):
    b = np.asarray(base_vals, dtype=np.float64)
    m = np.asarray(mod_vals, dtype=np.float64)
    ok = np.isfinite(b) & np.isfinite(m)
    b, m = b[ok], m[ok]
    if b.size < 6 or np.all(np.abs(m - b) < 1e-12):
        return np.nan, b.size
    return float(wilcoxon(m, b).pvalue), b.size


def equivalence_verdict(lo, hi, tol):
    if not np.isfinite(lo) or not np.isfinite(hi):
        return "not tested"
    if lo > -tol and hi < tol:
        return "equivalent (±{:g} s)".format(tol)
    if lo > tol or hi < -tol:
        return "not equivalent (> ±{:g} s)".format(tol)
    return "inconclusive (CI crosses ±{:g} s)".format(tol)


# ------------------------------ table ------------------------------
def build_table(base, model_data, brake_threshold, brake_label):
    rows = []

    def add_row(name, d, is_base=False):
        thw, ttc, acc = d["thw"], d["ttc"], d["acc"]
        n = d["n"] if d["n"] else 1
        row = {
            "Model": name,
            "Frames": d["n"],
            "THW_median(s)": nstat(thw, np.median),
            "THW_P5(s)": nstat(thw, lambda z: np.percentile(z, 5)),
            "THW_P95(s)": nstat(thw, lambda z: np.percentile(z, 95)),
            "KS_D_THW": np.nan if is_base else ks_distance(base["thw"], thw),
            "TTC_min(s)": nstat(d.get("ttc_cap", ttc), np.min),
            "TTC_P1(s)": nstat(d.get("ttc_cap", ttc), lambda z: np.percentile(z, 1)),
            "TTC_P5(s)": nstat(d.get("ttc_cap", ttc), lambda z: np.percentile(z, 5)),
            "Contact_frames_pct(%)": d.get("n_contact", 0) / n * 100.0,
            "TTC<1.5s_pct(%)": pct_lt(ttc, TTC_TH0),
            "TTC<3s_pct(%)": pct_lt(ttc, TTC_TH1),
            "TTC<5s_pct(%)": pct_lt(ttc, TTC_TH2),
            "TTC<3s_pct_no_deadband(%)": pct_lt(d["ttc0"], TTC_TH1),
            "TTC<3s_pct_cross_pair_median(%)": nstat(d["per_pair"].get("ttc3_pct", pd.Series(dtype=float)), np.median),
            "TTC<3s_pct_cross_pair_P90(%)": nstat(d["per_pair"].get("ttc3_pct", pd.Series(dtype=float)),
                                        lambda z: np.percentile(z, 90)),
            "Conflict_episodes<3s": d["ep3"],
            "Conflict_episodes<5s": d["ep5"],
            "Conflict_episodes_per_1k_frames": d["ep3"] / n * 1000.0,
            "TTC_censored_pct(%)": pct_censored(ttc, TTC_CAP),
            "Non_closing_frames_pct(%)": (float(np.mean(np.isinf(_obs(ttc))) * 100.0)
                            if _obs(ttc).size else np.nan),
            "gap<=0_frames": d.get("n_gap_le0", 0),
            "Pairs_with_gap<=0": d.get("n_pairs_gap_le0", 0),
            # "KS_D_TTC": np.nan if is_base else ks_distance(base["ttc"], ttc),
            "KS_D_TTC": np.nan if is_base else ks_ccdf_distance(base["ttc"], ttc, TTC_CAP),#calculate D

        }
        n_harsh = int(np.sum(acc <= brake_threshold)) if acc.size else 0
        row["Harsh_braking_count"] = n_harsh
        row[brake_label] = n_harsh / n * 1000.0
        rows.append(row)

    add_row(REAL_LABEL, base, is_base=True)
    for name, d in model_data.items():
        add_row(name, d, is_base=False)

    table = pd.DataFrame(rows)

    # --- tests ---
    ttc_censored = pct_censored(base["ttc"], TTC_CAP)
    ttc_degenerate = bool(np.isfinite(ttc_censored) and ttc_censored >= 95.0)

    stat_cols = []
    for name, d in model_data.items():
        idx = table.index[table["Model"] == name][0]

        mean_d, lo, hi, n_common = cluster_boot_diff(base, d, np.median)
        table.loc[idx, "Delta_THW_median(s)"] = mean_d
        table.loc[idx, "Delta_THW_90%CI"] = "[{:.2f}, {:.2f}]".format(lo, hi) if np.isfinite(lo) else ""
        table.loc[idx, "Equivalence_verdict(THW)"] = equivalence_verdict(lo, hi, TOL_THW_MED)
        table.loc[idx, "n_pairs"] = n_common

        p_thw, _ = wilcoxon_p(
            base["per_pair"]["thw_med"].reindex(d["per_pair"].index),
            d["per_pair"]["thw_med"],
        )
        table.loc[idx, "Wilcoxon_p_THW"] = p_thw

        if ttc_degenerate:
            table.loc[idx, "Delta_TTC_P5(s)"] = np.nan
            table.loc[idx, "Delta_TTC_90%CI"] = ""
            table.loc[idx, "Equivalence_verdict(TTC)"] = "reference degenerate, not tested"
            table.loc[idx, "Wilcoxon_p_TTC"] = np.nan
        else:
            mean_t, lo_t, hi_t, _ = cluster_boot_diff(base, d, lambda z: np.percentile(z, 5))
            table.loc[idx, "Delta_TTC_P5(s)"] = mean_t
            table.loc[idx, "Delta_TTC_90%CI"] = "[{:.2f}, {:.2f}]".format(lo_t, hi_t) if np.isfinite(lo_t) else ""
            table.loc[idx, "Equivalence_verdict(TTC)"] = equivalence_verdict(lo_t, hi_t, TOL_TTC_P5)
            p_ttc, _ = wilcoxon_p(
                base["per_pair"]["ttc_min"].reindex(d["per_pair"].index),
                d["per_pair"]["ttc_min"],
            )
            table.loc[idx, "Wilcoxon_p_TTC"] = p_ttc

    table.attrs["ttc_degenerate"] = ttc_degenerate
    table.attrs["ttc_censored"] = ttc_censored
    return table


# ----------------------------- figures -----------------------------
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman",
                       "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "legend.frameon": True,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "0.8",
        "savefig.dpi": 300,
    })
    return plt


MODEL_STYLE = [
    ("#1f77b4", "--", "o"),
    ("#d62728", "--", "s"),
    ("#2ca02c", "--", "^"),
    ("#9467bd", "--", "D"),
    ("#ff7f0e", "--", "v"),
    ("#8c564b", "--", "P"),
]


def _mstyle(i):
    c, ls, mk = MODEL_STYLE[i % len(MODEL_STYLE)]
    return {"color": c, "ls": ls, "lw": 1.5, "marker": mk, "markevery": 5,
            "ms": 2.6, "mfc": "none"}

def _mline(i):
    c, ls, _ = MODEL_STYLE[i % len(MODEL_STYLE)]
    return {"color": c, "ls": ls, "lw": 1.5}


def panel_tag(ax, text, y=0.035, size=10):
    """Panel tag placed inside the axes, centred near the bottom edge.

    Inside rather than below: a tag outside the axes forces a large bottom margin,
    which pushes the x label and the shared legend away from the curves. A white
    box keeps the text readable where the curves come close to zero.
    """
    ax.text(0.5, y, text, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=size, zorder=10,
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="none", alpha=0.85))


def draw_ccdf(base, model_data, table, path):
    """Two panels sharing one legend: (a) THW CCDF, (b) TTC CCDF with a zoomed inset.

    Layout rules, so the figure reads the way a reviewer expects:
      * both panels keep the full 0-1 axis, so a flat curve means "no conflict" and
        cannot be produced by a truncated axis;
      * the informative part of TTC (the low tail) is enlarged inside panel (b);
      * a single legend sits under the axes and carries the two numbers each model
        is judged by: the THW Kolmogorov-Smirnov distance and the TTC < 3 s share;
      * no explanatory sentence is placed inside the axes -- that belongs to the
        caption.
    """
    plt = _style()
    import numpy as np
    from matplotlib.lines import Line2D

    thw_p995 = np.nanpercentile(base["thw"], 99.5) if base["thw"].size else 4.0
    thw_cap = float(np.clip(np.ceil(thw_p995 * 2) / 2, 3.0, 12.0))

    g_thw, c_thw = ccdf(base["thw"], thw_cap)
    g_ttc, c_ttc = ccdf(base["ttc"], TTC_CAP, step=TTC_DRAW_STEP)

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2))

    # ---------------- (a) THW ----------------
    ax = axes[0]
    ax.plot(g_thw, c_thw, color="k", lw=2.2, zorder=6)
    for i, (name, d) in enumerate(model_data.items()):
        _, c = ccdf(d["thw"], thw_cap)
        ax.plot(g_thw, c, zorder=4, **_mstyle(i))
    for th in THW_THRESHOLDS:
        ax.axvline(th, color="0.6", ls=":", lw=0.7, zorder=1)
    ax.set_xlim(0, thw_cap)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("THW (s)")
    ax.set_ylabel("p (THW > x)")
    ax.set_title("")
    panel_tag(ax, "(a) Time headway", y=-0.16)

    # ---------------- (b) TTC ----------------
    ax = axes[1]
    # new add
    if TTC_SHOW_MEASURED:
        ax.plot(g_ttc, c_ttc, color="k", lw=2.2, zorder=6)
    for i, (name, d) in enumerate(model_data.items()):
        _, c = ccdf(d["ttc"], TTC_CAP, step=TTC_DRAW_STEP)
        ax.plot(g_ttc, c, zorder=4, **_mline(i))
    for th in (TTC_TH1, TTC_TH2):
        ax.axvline(th, color="0.6", ls=":", lw=0.7, zorder=1)
    ax.set_xlim(0, TTC_CAP)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("TTC (s)")
    ax.set_ylabel("p (TTC > x)")
    ax.set_title("")
    panel_tag(ax, "(b) Time to collision", y=-0.16)

    # ---- inset: the low-TTC tail ----
    # zoom_x = min(6.0, TTC_CAP)
    zoom_x = min(INSET_XMAX, TTC_CAP)
    # axins = ax.inset_axes([0.45, 0.17, 0.51, 0.36])
    axins = ax.inset_axes([0.45, 0.1, 0.51, 0.36])
    sel = g_ttc <= zoom_x
    curves = []
    for i, (name, d) in enumerate(model_data.items()):
        _, c = ccdf(d["ttc"], TTC_CAP, step=TTC_DRAW_STEP)
        curves.append(c[sel])
        axins.plot(g_ttc[sel], c[sel], **_mline(i))
    # new add
    if TTC_SHOW_MEASURED:
        axins.plot(g_ttc[sel], c_ttc[sel], color="k", lw=1.6, zorder=6)
        curves.append(c_ttc[sel])
    for th in (TTC_TH0, TTC_TH1, TTC_TH2):
        if th <= zoom_x:
            axins.axvline(th, color="0.6", ls=":", lw=0.6)
    lo = float(np.nanmin(np.concatenate(curves))) if curves else 0.9
    lo = min(max(np.floor(lo * 20) / 20, 0.0), 0.95)
    axins.set_xlim(0, zoom_x)
    axins.set_ylim(lo, 1.001)
    # axins.set_xticks([0, 1, 2, 3, 4, 5, 6])
    # tick step follows the window so 0-20 s does not turn into 21 labels
    xt_step = 1.0 if zoom_x <= 6.5 else (2.0 if zoom_x <= 12.5 else 5.0)
    axins.set_xticks(np.arange(0.0, zoom_x + 1e-9, xt_step))

    axins.set_yticks(np.round(np.linspace(np.ceil(lo * 20) / 20, 1.0, 3), 2))
    axins.tick_params(labelsize=6.6, direction="in", top=True, right=True, pad=1.5)
    axins.set_xlabel("TTC (s)", fontsize=6.8, labelpad=1.0)
    axins.set_ylabel("p (TTC > x)", fontsize=6.8, labelpad=1.0)
    axins.set_title("0-{:g} s".format(zoom_x), fontsize=6.8, pad=2.0)
    axins.grid(alpha=0.25, lw=0.5)
    axins.set_facecolor("white")
    for sp in axins.spines.values():
        sp.set_linewidth(0.7)

    # ---------------- per-panel legend ----------------
    # Each panel carries ONLY the number that belongs to it: the THW panel the
    # Kolmogorov-Smirnov distance on THW, the TTC panel the TTC < 3 s share.
    # Putting both numbers in both panels invites the reader to compare a THW
    # distance with a TTC share, which are not the same kind of quantity.
    # (a) keeps the recorded curve in its legend; (b) does not draw the recorded
    # TTC curve at all (TTC_SHOW_MEASURED = False), so it must not advertise it.
    h_thw = [Line2D([], [], color="k", lw=2.2, label=REAL_LABEL)]
    # h_ttc = []
    # new add
    h_ttc = ([Line2D([], [], color="k", lw=2.2, label=REAL_LABEL)]
             if TTC_SHOW_MEASURED else [])
    for i, (name, d) in enumerate(model_data.items()):
        row = table.loc[table["Model"] == name].iloc[0]
        h_thw.append(Line2D([], [], label="{}  (D = {:.3f})".format(
            name, row["KS_D_THW"]), **_mstyle(i)))
        # h_ttc.append(Line2D([], [], label="{}  ({:.1f}% TTC < {:g} s)".format(
        #     name, row["TTC<3s_pct(%)"], TTC_TH1), **_mline(i)))
        # with D
        h_ttc.append(Line2D([], [], label="{}  (D = {:.3f})".format(
            name, row["KS_D_TTC"]), **_mline(i)))
        # keep both info
        # h_ttc.append(Line2D([], [], label="{}  (D = {:.3f}; {:.1f}% TTC < {:g} s)".format(
        #     name, row["KS_D_TTC"], row["TTC<3s_pct(%)"], TTC_TH1), **_mline(i)))



    leg_kw = dict(ncol=1, frameon=True, framealpha=0.85, fontsize=8,
                  handlelength=1.8, handletextpad=0.5, labelspacing=0.28,
                  borderpad=0.35, borderaxespad=0.0)
    axes[0].legend(handles=h_thw, loc="upper right",
                   bbox_to_anchor=(0.985, 0.985), **leg_kw)
    # axes[1].legend(handles=h_ttc, loc="center left",
    #                bbox_to_anchor=(0.015, 0.70), **leg_kw)
    axes[1].legend(handles=h_ttc, loc="center left",
                   bbox_to_anchor=(0.015, LEG_Y_TTC), **leg_kw)


    fig.subplots_adjust(left=0.075, right=0.985, top=0.94, bottom=0.135, wspace=0.22)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("figure: {}".format(path))


def draw_hist(base, model_data, path):
    plt = _style()
    import numpy as np

    thw_p99 = np.nanpercentile(base["thw"], 99.0) if base["thw"].size else 5.0
    thw_cap = float(np.clip(np.ceil(thw_p99), 3.0, 10.0))
    bins_thw = np.arange(0, thw_cap + 0.25, 0.25)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.9))
    # fig, axes = plt.subplots(1, 2, figsize=HIST_FIGSIZE,
    #                          gridspec_kw={"width_ratios": HIST_WIDTH_RATIO})


    def _density(x, bins):
        x = _finite(x)
        if x.size == 0:
            return np.zeros(len(bins) - 1)
        w = np.ones(x.size) / x.size * 100.0
        h, _ = np.histogram(x, bins=bins, weights=w)
        return h

    # ---- (a) THW histogram ----
    ax = axes[0]
    ax.axvspan(0, 1.0, color="#d62728", alpha=0.07, lw=0)
    ax.axvspan(1.0, 2.0, color="#ff7f0e", alpha=0.06, lw=0)
    ax.step(bins_thw[:-1], _density(base["thw"], bins_thw), where="post",
            color="k", lw=2.0, label=REAL_LABEL, zorder=6)
    for i, (name, d) in enumerate(model_data.items()):
        ax.step(bins_thw[:-1], _density(d["thw"], bins_thw), where="post",
                color=_mstyle(i)["color"], lw=1.3, ls="--", label=name, zorder=4)
    ax.set_xlim(0, thw_cap)
    ax.set_xlabel("Time headway (s)")
    ax.set_ylabel("Percentage of frames (%)")
    ax.set_title("")
    panel_tag(ax, "(a) The distribution of THW", y=-0.15)
    ymax = max([np.nanmax(_density(d["thw"], bins_thw)) for d in
                list(model_data.values()) + [base]] + [1.0])
    ax.set_ylim(0, ymax * 1.28)
    ax.legend(loc="best", handlelength=2.2,
              labelspacing=0.3, framealpha=0.92, fontsize=10)

    # ---- (b) exposure ----
    ax = axes[1]
    cens_base = pct_censored(base["ttc"], TTC_CAP)
    # the recorded trajectories have no TTC exposure on these recordings (all
    # frames are censored), so panel (b) shows the models only
    # names = list(model_data)
    # data_all = dict(model_data)
    TH_B1, TH_B2 = TTC_TH1, 10.0          # 3 s / 6 s, only affects this plot
    names = [REAL_LABEL] + list(model_data)
    data_all = {REAL_LABEL: base}
    data_all.update(model_data)


    if cens_base >= 50.0:
        # v3 = [pct_lt(data_all[n]["ttc"], TTC_TH1) for n in names]
        # v5 = [pct_lt(data_all[n]["ttc"], TTC_TH2) for n in names]
        v3 = [pct_lt(data_all[n]["ttc"], TH_B1) for n in names]
        v6 = [pct_lt(data_all[n]["ttc"], TH_B2) for n in names]
        ep = [data_all[n]["ep3"] / max(data_all[n]["n"], 1) * 1000.0 for n in names]
        x = np.arange(len(names))
        # w = 0.2
        w = HIST_BAR_W
        off = w / 2 + HIST_BAR_GAP  # gap between two bars
        # b1 = ax.bar(x - w / 2, v3, w, color="#c0392b", alpha=0.9,
        #             label="TTC < {:g} s".format(TTC_TH1), edgecolor="white", lw=0.4)
        # b2 = ax.bar(x + w / 2, v5, w, color="#e59866", alpha=0.95,
        #             label="TTC < {:g} s".format(TTC_TH2), edgecolor="white", lw=0.4)
        # top = max([max(v5), max(v3), 0.6])
        b1 = ax.bar(x - off, v3, w, color="#c0392b", alpha=0.9,
                    label="TTC < {:g} s".format(TH_B1), edgecolor="white", lw=0.4)
        b2 = ax.bar(x + off, v6, w, color="#e59866", alpha=0.95,
                    label="TTC < {:g} s".format(TH_B2), edgecolor="white", lw=0.4)
        top = max([max(v6), max(v3), 0.6])
        for bars in (b1, b2):
            for r in bars:
                h = r.get_height()
                if h < 0.05:
                    continue
                ax.text(r.get_x() + r.get_width() / 2, h + top * 0.02,
                        "{:.1f}".format(h), ha="center", va="bottom", fontsize=8)
        short = {"Centroid-guided IDM": "Centroid-guided IDM",
                 "Dynamic IDM": "Dynamic IDM", "LD-IDM": "LD-IDM", REAL_LABEL: "RealTrajectory"}
        ax.set_xticks(x)
        ax.set_xticklabels(["{}\n{:.2f} ep/1k".format(short.get(n, n), e)
                            for n, e in zip(names, ep)], fontsize=7.2)
        ax.set_ylabel("Percentage of frames (%)")
        ax.set_title("")
        panel_tag(ax, "(b) Percentage of low-TTC frames", y=-0.15)
        ax.set_ylim(0, top * 1.20)
        # ax.margins(x=0.07)
        ax.set_xlim(-0.55, len(names) - 0.45)
        ax.grid(alpha=0.25, axis="y")
        ax.grid(False, axis="x")
        ax.legend(loc="best", handlelength=1.6, labelspacing=0.3, fontsize=9)
    else:
        ax.axvspan(0, TTC_TH1, color="#d62728", alpha=0.07, lw=0)
        ax.axvspan(TTC_TH1, TTC_TH2, color="#ff7f0e", alpha=0.06, lw=0)
        bins_ttc_sub = np.arange(0, TTC_CAP, 0.25)

        def _dens_sub(x):
            x = _finite(x)
            if x.size == 0:
                return np.zeros(len(bins_ttc_sub) - 1)
            xs = x[x < TTC_CAP - 1e-6]
            w_ = np.ones(xs.size) / max(x.size, 1) * 100.0
            h, _ = np.histogram(xs, bins=bins_ttc_sub, weights=w_)
            return h

        ax.step(bins_ttc_sub[:-1], _dens_sub(base["ttc"]), where="post",
                color="k", lw=2.0, label=REAL_LABEL, zorder=6)
        for i, (name, d) in enumerate(model_data.items()):
            ax.step(bins_ttc_sub[:-1], _dens_sub(d["ttc"]), where="post",
                    color=_mstyle(i)["color"], lw=1.3, ls="--", label=name, zorder=4)
        ax.set_xlim(0, TTC_CAP)
        ax.set_xlabel("Time-to-collision (s)")
        ax.set_ylabel("Percentage of frames (%)")
        ax.set_title("")
        panel_tag(ax, "(b) TTC distribution", y=0.92)
        ax.legend(loc="best", handlelength=2.2, labelspacing=0.3, fontsize=9)

    # fig.tight_layout(pad=0.6)
    fig.tight_layout(pad=0.6, w_pad=HIST_W_PAD)

    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("figure: {}".format(path))


# ------------------------------- main -------------------------------
def main():
    print("Loading measured data ...")
    real = load_real(REAL_PATH)
    print("pairs: {}".format(len(real)))
    if CHECK_GAP:
        check_gap_convention(real)

    sign, gap_med = gap_sign(real)
    base = metrics_for(real, None, sign=sign)
    print("measured frames (FV only): {}".format(base["n"]))

    print("Loading models ...")
    model_data = {}
    for name, path in MODELS.items():
        if not os.path.exists(path):
            print("  [skip] {}: file not found -> {}".format(name, path))
            continue
        d = metrics_for(real, path, sign=sign)   # FV rows only, see docstring (F)
        if not d["keys"]:
            print("  [skip] {}: no overlapping pair".format(name))
            continue
        model_data[name] = d
        print("  ok {}: pairs={} frames={}".format(name, len(d["keys"]), d["n"]))

    if not model_data:
        raise SystemExit("No model file found. Check MODELS paths.")

    # harsh braking: fixed threshold, plus a percentile fallback if it has no power
    n_base_harsh = int(np.sum(base["acc"] <= A_BRAKE)) if base["acc"].size else 0
    brake_threshold = A_BRAKE
    brake_label = "Harsh_braking_per_1k(-3.0)"
    if n_base_harsh == 0 and base["acc"].size:
        brake_threshold = float(np.percentile(base["acc"], A_BRAKE_PCT))
        brake_label = "Harsh_braking_per_1k(measured_P{:.0f})".format(A_BRAKE_PCT)
        print(
            "\n[note] measured data contains no frame below {:.1f} m/s^2 "
            "(min = {:.3f}); the fixed threshold has no power. "
            "Falling back to the {:.0f}th percentile of measured acceleration "
            "= {:.4f} m/s^2.".format(
                A_BRAKE, float(np.min(base["acc"])), A_BRAKE_PCT, brake_threshold
            )
        )

    table = build_table(base, model_data, brake_threshold, brake_label)

    # CCDF tables
    thw_p995 = np.nanpercentile(base["thw"], 99.5) if base["thw"].size else 4.0
    thw_cap = float(np.clip(np.ceil(thw_p995 * 2) / 2, 3.0, 12.0))
    g_thw, c_thw = ccdf(base["thw"], thw_cap)
    g_ttc, c_ttc = ccdf(base["ttc"], TTC_CAP)
    ccdf_thw = pd.DataFrame({"THW(s)": g_thw, REAL_LABEL: c_thw})
    ccdf_ttc = pd.DataFrame({"TTC(s)": g_ttc, REAL_LABEL: c_ttc})
    for name, d in model_data.items():
        ccdf_thw[name] = ccdf(d["thw"], thw_cap)[1]
        ccdf_ttc[name] = ccdf(d["ttc"], TTC_CAP)[1]

    # per-pair sheet
    per_pair_out = base["per_pair"][["thw_med", "ttc_min", "harsh_fixed"]].rename(
        columns={
            "thw_med": "THW_median_measured",
            "ttc_min": "TTC_min_measured",
            "harsh_fixed": "Harsh_brake_frames_measured",
        }
    )
    for name, d in model_data.items():
        per_pair_out["THW_median_" + name] = d["per_pair"]["thw_med"]
        per_pair_out["TTC_min_" + name] = d["per_pair"]["ttc_min"]

    worst_frames = pd.DataFrame()
    blocks = []
    for name, d in list(model_data.items()) + [(REAL_LABEL, base)]:
        wdf = d.get("worst")
        if wdf is None or wdf.empty:
            continue
        wdf = wdf.nsmallest(WORST_TOPN, "ttc_s").copy()
        wdf.insert(0, "Model", name)
        blocks.append(wdf)
    if blocks:
        worst_frames = pd.concat(blocks, ignore_index=True)

    os.makedirs(OUT_DIR or ".", exist_ok=True)
    with pd.ExcelWriter(OUT_XLSX) as w:
        table.to_excel(w, sheet_name="Comparison_table", index=False)
        ccdf_thw.to_excel(w, sheet_name="CCDF_THW", index=False)
        ccdf_ttc.to_excel(w, sheet_name="CCDF_TTC", index=False)
        per_pair_out.to_excel(w, sheet_name="Per_pair_metrics")
        if not worst_frames.empty:
            worst_frames.to_excel(w, sheet_name="Worst_frames", index=False)

    try:
        draw_ccdf(base, model_data, table, OUT_FIG_CCDF)
    except Exception as e:  # pragma: no cover
        print("ccdf figure skipped: {}".format(e))
    if MAKE_HIST:
        try:
            draw_hist(base, model_data, OUT_FIG_HIST)
        except Exception as e:  # pragma: no cover
            print("hist figure skipped: {}".format(e))

    # ---------------------------- console ----------------------------
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 40)
    print("\n" + "=" * 110)
    print("TTC: cap={:.0f} s, min closing speed={:.2f} m/s".format(TTC_CAP, TTC_DV_MIN))
    print("gap definition: {}".format(
        "dhw column of the dataset (legacy, subtracts the follower length)"
        if GAP_MODE == "dhw"
        else "coordinate gap x_LV - x_FV - L_LV within each file "
             "(model file = that model's own leader; measured = recorded leader)"))
    print("leader side: {}".format(
        "each model file's own LV rows (MODEL_SIDE_LEADER=True)"
        if MODEL_SIDE_LEADER else "measured data on the same frames (legacy)"))
    print("TTC value: {}".format(
        "true TTC, inf = never collides (BM_TTC_TRUE)"
        if TTC_KEEP_TRUE else "clipped to TTC_CAP={:.0f} s".format(TTC_CAP)))
    print("Comparison table (can be used directly as Table 4 in the paper)")
    cols = [
        "Model", "THW_median(s)", "THW_P5(s)", "THW_P95(s)", "KS_D_THW",
        "TTC<1.5s_pct(%)", "TTC<3s_pct(%)", "TTC<3s_pct_no_deadband(%)",
        "TTC<3s_pct_cross_pair_median(%)", "Conflict_episodes<3s", "Conflict_episodes_per_1k_frames", brake_label,
    ]
    cols = [c for c in cols if c in table.columns]
    print(table[cols].round(3).to_string(index=False))

    if not worst_frames.empty:
        print("\nWorst TTC frames ({} frames per model, used to trace where TTC_min comes from)".format(WORST_TOPN))
        wc = ["Model", "pair", "frame", "gap_m", "gap_meas_m", "dv_mps", "v_fv", "a_fv", "ttc_s"]
        print(worst_frames[wc].round(3).head(24).to_string(index=False))
        ct = table[["Model", "Contact_frames_pct(%)", "TTC_min(s)", "TTC<3s_pct(%)",
                    "TTC<3s_pct_cross_pair_median(%)", "Conflict_episodes<3s"]]
        print("\nContact / conflict concentration")
        print(ct.round(3).to_string(index=False))

    # ---- gap <= 0 frames: excluded from THW / TTC, counted here ----
    print("\nFrames with gap <= 0 (excluded from THW / TTC statistics, counted separately)")
    gz = []
    for name, d in list(model_data.items()) + [(REAL_LABEL, base)]:
        nn = d["n"] if d["n"] else 1
        gz.append({
            "Model": name,
            "Total_frames": d["n"],
            "gap<=0_frames": d.get("n_gap_le0", 0),
            "Pct_of_frames(%)": d.get("n_gap_le0", 0) / nn * 100.0,
            "Pairs_with_gap<=0": d.get("n_pairs_gap_le0", 0),
            "Total_following_pairs": len(d["keys"]),
        })
    print(pd.DataFrame(gz).round(3).to_string(index=False))
    print("Note: gap = x_LV - x_FV - L_LV within each file; on these frames the follower "
          "has entered the leader's body, so THW/TTC are undefined and excluded from "
          "statistics. The denominator for TTC percentiles is total frames minus this column.")

    # ---- why the TTC panel sits where it sits (diagnosis, no figure change) ----
    # TTC = gap / dv is dominated by the closing speed: a model whose dv tail is
    # 1 m/s heavier than the measured one lands an order of magnitude lower on the
    # TTC axis, with an unchanged THW. This block separates the two causes.
    print("\nTTC cause diagnosis (closing speed dv = v_follower - v_leader, negative = follower slower)")
    diag = []
    for name, d in list(model_data.items()) + [(REAL_LABEL, base)]:
        dv = _finite(d.get("dv", np.array([])))
        sg = _finite(d.get("sgap", np.array([])))
        diag.append({
            "Model": name,
            "Frames": d["n"],
            "gap_median(m)": float(np.median(sg)) if sg.size else np.nan,
            "dv_P50(m/s)": float(np.percentile(dv, 50)) if dv.size else np.nan,
            "dv_P90(m/s)": float(np.percentile(dv, 90)) if dv.size else np.nan,
            "P(dv>1)(%)": float(np.mean(dv > 1.0) * 100.0) if dv.size else np.nan,
            "P(dv>2)(%)": float(np.mean(dv > 2.0) * 100.0) if dv.size else np.nan,
            "TTC<3s(%)": pct_lt(d["ttc"], TTC_TH1),
            "TTC_censored(%)": pct_censored(d["ttc"], TTC_CAP),
        })
    print(pd.DataFrame(diag).round(3).to_string(index=False))
    print("Interpretation: first check P(dv>1) and gap_median. If both are close to "
          "measured but TTC<3s is still high, the difference comes from the tail "
          "shape of dv (speed control accuracy); if gap_median differs by >5 m, "
          "it indicates a dhw convention / coordinate frame mismatch -- fix the "
          "generator first, do not draw conclusions from the TTC panel.")

    print("\nStatistical tests (equivalence: pooled distribution + cluster bootstrap over pairs, 90% CI, margin ±{:g} s)".format(TOL_THW_MED))
    stat_cols = [
        "Model", "Delta_THW_median(s)", "Delta_THW_90%CI", "Equivalence_verdict(THW)",
        "Wilcoxon_p_THW", "Delta_TTC_P5(s)", "Delta_TTC_90%CI", "Equivalence_verdict(TTC)",
    ]
    stat_cols = [c for c in stat_cols if c in table.columns]
    print(table[stat_cols].to_string(index=False))
    print("=" * 110)

    # ---- where does the conflict exposure come from? (top pairs, first model) ----
    first = next(iter(model_data))
    pp = model_data[first]["per_pair"]
    if "ttc3_pct" in pp.columns and pp["ttc3_pct"].notna().any():
        top = pp.sort_values("ttc3_pct", ascending=False).head(5)
        print("\nTop 5 pairs with highest conflict exposure ({} , by TTC<{:.0f}s frame percentage)".format(first, TTC_TH1))
        for pid, r in top.iterrows():
            print("   pair {:>10s}  TTC<{:.0f}s {:6.1f}%  frames {:5d}  TTCmin {:5.2f} s".format(
                str(pid), TTC_TH1, r["ttc3_pct"], int(r["n"]), r["ttc_min"]))

    if table.attrs.get("ttc_degenerate"):
        print(
            "\n[note] Measured TTC never drops below {:.0f} s ({:.1f}% of frames censored at {:.0f} s). "
            "Distributional equivalence tests for TTC are invalid. The main text should "
            "report 'zero critical conflicts + high-risk percentage + conflict episode count', "
            "and note that this recording contains no strong approaching/braking events "
            "(note: THW is bimodal, indicating mixed congested car-following and free-flow; "
            "do NOT describe it as 'steady-state free flow').".format(
                TTC_TH2, pct_censored(base["ttc"], TTC_CAP), TTC_CAP
            )
        )
    print("\noutput: {}".format(OUT_XLSX))


if __name__ == "__main__":
    main()