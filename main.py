#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads one JSON line per .in file from MAKEFUN_INPUT_DIR (default /input),
classifies the trend of the vibration series and estimates the onset of any
change, and writes one JSON line per .out file to MAKEFUN_OUTPUT_DIR
(default /output) with the same stem.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data (rules A/B/C of the brief).

Method (standard library only):
  * Inactive low-floor readings are separated from active readings by the
    largest multiplicative gap in the sorted values.
  * Isolated sensor glitches are flagged when a reading deviates strongly
    from the medians on both sides.
  * Confirmed changes are found with exact least-squares scans (prefix
    sums, O(n)) of two models on log amplitudes: a single step and a
    flat-then-linear rise.  A change must clear a magnitude floor and a
    significance threshold, and satisfy the brief's confirmation counts
    and spans.
  * A spike is recognised when the late level recovers toward the earlier
    baseline while the middle was clearly elevated; when no confirmed
    change exists a binned two-change-point scan looks for a bump.
  * step vs rise is decided by the late slope and the late-vs-mid level,
    since a step plateaus while a rise keeps climbing.
  * A rise's onset is refined with a sustained-departure test, because a
    log-linear fit of a raw-linear rise places its kink too early.
  * A clear upward departure confined to the last 2-5 elevated readings
    (rule C) yields insufficient_data.
"""

import json
import math
import os

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

LOG = math.log
MIN_ELEV = LOG(1.15)          # magnitude floor for a real change (15%)
GLITCH_FACTOR = 2.2           # isolated deviation factor for a glitch
FLOOR_GAP = LOG(1.45)         # min log gap that marks the floor cluster


# ---------------------------------------------------------------- helpers

def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] * (hi - pos) + s[hi] * (pos - lo)


def iqr(xs):
    """Interquartile range in log units: the operating spread of a level."""
    return quantile(xs, 0.75) - quantile(xs, 0.25)


def robust_sigma(vals):
    """Robust scale of a list of numbers (MAD based)."""
    if len(vals) < 3:
        return 0.0
    med = median(vals)
    return 1.4826 * median([abs(x - med) for x in vals])


def noise_sigma(y):
    """Noise scale of log values.

    Successive differences see the local noise (and are blind to slow
    level shifts), while the global MAD sees the whole spread.  Take the
    larger of the difference-based scale and half the global scale, so a
    genuine change does not inflate the noise estimate too far, while
    wandering noise is not underestimated either.
    """
    if len(y) < 4:
        return 0.05
    med = median(y)
    glob = robust_sigma([yy - med for yy in y])
    diffs = [abs(y[i + 1] - y[i]) for i in range(len(y) - 1)]
    diff = 1.4826 * median(diffs) / math.sqrt(2.0)
    # cap the global contribution: a genuine change must not inflate the
    # noise scale far beyond the local (difference-based) scale
    return max(diff, min(0.5 * glob, 2.0 * diff), 0.01)


def slope_se(t, y):
    """Least-squares slope of y vs t and its standard error."""
    n = len(t)
    if n < 3:
        return 0.0, 1e9
    mt = sum(t) / n
    my = sum(y) / n
    sxx = sum((t[i] - mt) ** 2 for i in range(n))
    if sxx <= 0:
        return 0.0, 1e9
    sxy = sum((t[i] - mt) * (y[i] - my) for i in range(n))
    slope = sxy / sxx
    sse = 0.0
    for i in range(n):
        r = y[i] - my - slope * (t[i] - mt)
        sse += r * r
    dof = n - 2
    if dof <= 0:
        return slope, 1e9
    se = math.sqrt(sse / dof / sxx)
    return slope, se


# ---------------------------------------------------------------- floor

def floor_threshold(t, values):
    """Return a value v0 such that readings <= v0 are inactive floor readings.

    The floor cluster is separated from the active readings by the largest
    multiplicative gap in the sorted values.  A low cluster only counts as
    floor when it also sits far below the active level right next to it in
    time: a pre-change baseline separated from a later rise by a value gap
    must not be eaten as floor, so the median ratio of a low reading to
    its nearest active reading in time must be at most 0.35.
    Returns None when no floor cluster is detectable.
    """
    pairs = sorted(zip(t, values))
    s = sorted(values)
    n = len(s)
    if n < 8:
        return None
    cands = []
    for i in range(1, n):
        if s[i - 1] <= 0 or s[i] <= 0:
            continue
        gap = LOG(s[i] / s[i - 1])
        if gap < FLOOR_GAP:
            continue
        if i < 2 or n - i < 5:
            continue
        if s[i - 1] > 0.5 * median(s[i:]):
            continue
        cands.append((gap, i))
    if not cands:
        return None
    max_gap = max(g for g, _ in cands)
    # among near-maximal gaps take the lowest split (the floor is the bottom)
    best_i = min(i for g, i in cands if g >= 0.9 * max_gap)
    thr = s[best_i - 1]
    # nearest-active ratio guard: for each low reading, the nearest
    # non-low reading in time (linear passes over the time-sorted pairs).
    # Isolated glitches must not serve as the reference: a single x3
    # glitch sitting inside a pre-change baseline would make every
    # baseline reading look like floor (ratio ~1/3) even though the real
    # next active level is only ~2x higher.
    is_low = [p[1] <= thr for p in pairs]
    gl = flag_glitches([p[1] for p in pairs])
    is_ref = [not is_low[j] and not gl[j] for j in range(n)]
    left = [None] * n
    last = None
    for j in range(n):
        if is_ref[j]:
            last = j
        left[j] = last
    right = [None] * n
    last = None
    for j in range(n - 1, -1, -1):
        if is_ref[j]:
            last = j
        right[j] = last
    ratios = []
    for j in range(n):
        if not is_low[j]:
            continue
        cand = []
        if left[j] is not None:
            cand.append(left[j])
        if right[j] is not None:
            cand.append(right[j])
        if not cand:
            continue
        k = min(cand, key=lambda kk: abs(pairs[kk][0] - pairs[j][0]))
        if pairs[k][1] > 0:
            ratios.append(pairs[j][1] / pairs[k][1])
    if ratios and median(ratios) > 0.35:
        return None
    return thr


# ---------------------------------------------------------------- glitches

def flag_glitches(vals):
    """Flag isolated readings that deviate strongly from both neighbours.

    Edge readings have neighbours on one side only and are judged against
    that side: a lone x3 spike on the very last reading is a glitch, not
    a departure (rule C needs 2-5 elevated readings).
    """
    n = len(vals)
    gl = [False] * n
    for i in range(n):
        prev = vals[max(0, i - 3):i]
        nxt = vals[i + 1:i + 4]
        if not prev and not nxt:
            continue
        if prev and nxt:
            pm = median(prev)
            nm = median(nxt)
            lo = pm if pm < nm else nm
            hi = nm if pm < nm else pm
        elif prev:
            lo = hi = median(prev)
        else:
            lo = hi = median(nxt)
        if vals[i] > GLITCH_FACTOR * hi or vals[i] < lo / GLITCH_FACTOR:
            gl[i] = True
    return gl


# ------------------------------------------------------- least-squares scan

def scan_changes(t, y):
    """Scan every split for the best step and best flat-then-linear models.

    t, y are the active non-glitch times and log values, sorted by time.
    Returns (best_step, best_rise, null_sse) where each best is
    (sse, k, a, b_or_s) or None.  All SSEs are in log space.
    """
    return _scan_hockey(t, y)


def scan_rise_wraw(t, v):
    """Scan the flat-then-linear rise in RAW value space, weighted by 1/v^2.

    A rise that is linear in raw amplitude is concave in log space, so a
    log-linear fit places its kink too early; an unweighted raw fit is
    dragged late by the large late values.  Weighting by 1/v^2 makes the
    fit minimise relative errors (like log residuals) while keeping the
    raw-linear shape, and prefix sums keep it O(n).  Scored by its
    log-space SSE, so it is comparable with the log-space models.
    Returns (sse_log, k, a, s) or None.
    """
    n = len(t)
    w = [1.0 / (x * x) for x in v]
    pw = [0.0] * (n + 1)
    pwt = [0.0] * (n + 1)
    pwt2 = [0.0] * (n + 1)
    pwv = [0.0] * (n + 1)
    pwtv = [0.0] * (n + 1)
    pwv2 = [0.0] * (n + 1)
    for i in range(n):
        pw[i + 1] = pw[i] + w[i]
        pwt[i + 1] = pwt[i] + w[i] * t[i]
        pwt2[i + 1] = pwt2[i] + w[i] * t[i] * t[i]
        pwv[i + 1] = pwv[i] + w[i] * v[i]
        pwtv[i + 1] = pwtv[i] + w[i] * t[i] * v[i]
        pwv2[i + 1] = pwv2[i] + w[i] * v[i] * v[i]
    tot_w = pw[n]
    tot_wv = pwv[n]
    tot_wv2 = pwv2[n]
    best = None  # (sse_w, k, a, s); the kink is picked by weighted SSE
    t0 = t[0]
    tn = t[-1]
    for k in range(6, n - 6):
        if t[k - 1] - t0 < 10.0:
            continue
        if tn - t[k] < 14.0:
            continue
        n2 = n - k
        tau = t[k]
        sw1 = pw[k]
        sw2 = tot_w - sw1
        swv1 = pwv[k]
        swv2 = tot_wv - swv1
        swt2 = pwt[n] - pwt[k]
        swt2_2 = pwt2[n] - pwt2[k]
        swtv2 = pwtv[n] - pwtv[k]
        swu = swt2 - sw2 * tau
        swu2 = swt2_2 - 2.0 * tau * swt2 + sw2 * tau * tau
        swuv = swtv2 - tau * swv2
        det = (sw1 + sw2) * swu2 - swu * swu
        if det > 1e-18:
            a = ((swv1 + swv2) * swu2 - swu * swuv) / det
            s = ((sw1 + sw2) * swuv - swu * (swv1 + swv2)) / det
            if s > 0.0 and a > 0.0:
                sse_w = tot_wv2 - a * tot_wv - s * swuv
                if sse_w < 0.0:
                    sse_w = 0.0
                if best is None or sse_w < best[0]:
                    best = (sse_w, k, a, s)
    if best is None:
        return None
    _, k, a, s = best
    tau = t[k]
    sse_log = 0.0
    for i in range(n):
        u = t[i] - tau
        m = a + s * u if u > 0.0 else a
        if m <= 0.0:
            return None
        r = LOG(v[i]) - LOG(m)
        sse_log += r * r
    return (sse_log, k, a, s)


def _scan_hockey(t, y):
    n = len(t)
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    pty = [0.0] * (n + 1)
    py2 = [0.0] * (n + 1)
    for i in range(n):
        pt[i + 1] = pt[i] + t[i]
        pt2[i + 1] = pt2[i] + t[i] * t[i]
        py[i + 1] = py[i] + y[i]
        pty[i + 1] = pty[i] + t[i] * y[i]
        py2[i + 1] = py2[i] + y[i] * y[i]
    tot_y = py[n]
    tot_y2 = py2[n]
    null_sse = tot_y2 - tot_y * tot_y / n if n else 0.0

    best_step = None  # (sse, k, a, b)
    best_rise = None  # (sse, k, a, s)
    t0 = t[0]
    tn = t[-1]
    for k in range(6, n - 6):
        # confirmation counts / spans (pre: points [0,k), post: [k,n))
        if t[k - 1] - t0 < 10.0:
            continue
        if tn - t[k] < 14.0:
            continue
        n1 = k
        n2 = n - k
        sy1 = py[k]
        sy2 = tot_y - sy1
        sy2_1 = py2[k]
        sy2_2 = tot_y2 - sy2_1
        # --- step model ---
        sse1 = sy2_1 - sy1 * sy1 / n1
        sse2 = sy2_2 - sy2 * sy2 / n2
        sse_step = sse1 + sse2
        if best_step is None or sse_step < best_step[0]:
            best_step = (sse_step, k, sy1 / n1, sy2 / n2)
        # --- rise model: y = a for t<tau, a + s*(t-tau) after, tau = t[k] ---
        tau = t[k]
        st2 = pt[n] - pt[k]
        st2_2 = pt2[n] - pt2[k]
        sty2 = pty[n] - pty[k]
        su = st2 - n2 * tau
        su2 = st2_2 - 2.0 * tau * st2 + n2 * tau * tau
        suy = sty2 - tau * sy2
        det = (n1 + n2) * su2 - su * su
        if det > 1e-12:
            a = (tot_y * su2 - su * suy) / det
            s = ((n1 + n2) * suy - su * tot_y) / det
            if s > 0.0:
                sse_rise = tot_y2 - a * tot_y - s * suy
                if sse_rise < 0.0:
                    sse_rise = 0.0
                if best_rise is None or sse_rise < best_rise[0]:
                    best_rise = (sse_rise, k, a, s)
    return best_step, best_rise, null_sse


# ---------------------------------------------------------------- spike scan

def scan_spike(t, y, sigma):
    """Binned two-change-point scan for a bump that recovers.

    Returns (onset, i, j) or None.  t, y are active non-glitch times and
    log values.
    """
    n = len(t)
    if n < 15:
        return None
    span = t[-1] - t[0]
    if span <= 0:
        return None
    width = span / 120.0
    if width < 0.5:
        width = 0.5
    if width > 10.0:
        width = 10.0
    nb = int(span / width) + 1
    if nb < 8:
        return None
    bins = [[] for _ in range(nb)]
    for i in range(n):
        b = int((t[i] - t[0]) / width)
        if b >= nb:
            b = nb - 1
        bins[b].append(y[i])
    bt = []   # bin centre time
    bv = []   # bin median log value
    for b in range(nb):
        if bins[b]:
            bt.append(t[0] + (b + 0.5) * width)
            bv.append(median(bins[b]))
    m = len(bv)
    if m < 8:
        return None
    pb = [0.0] * (m + 1)
    for i in range(m):
        pb[i + 1] = pb[i] + bv[i]
    best = None  # (score, i, j, pre, mid, post)
    for i in range(2, m - 3):
        for j in range(i + 2, m - 1):
            npre = i
            nmid = j - i + 1
            npost = m - 1 - j
            if npre < 2 or npost < 2:
                continue
            if bt[j] - bt[i] < 2.0:
                continue
            pre = pb[i] / npre
            mid = (pb[j + 1] - pb[i]) / nmid
            post = (pb[m] - pb[j + 1]) / npost
            elev = min(mid - pre, mid - post)
            rec = abs(post - pre)
            if elev <= 0.0:
                continue
            score = elev - 0.5 * rec
            if best is None or score > best[0]:
                best = (score, i, j, pre, mid, post)
    if best is None:
        return None
    _, i, j, pre, mid, post = best
    elev = min(mid - pre, mid - post)
    if elev < max(LOG(1.2), 2.5 * sigma):
        return None
    if abs(post - pre) > max(LOG(1.3), 2.5 * sigma):
        return None
    # a spike is a one-off elevation: if the same level recurs as a
    # sustained block elsewhere it is a recurring operating level, not a
    # spike.  Scattered baseline readings near the level do not count:
    # only a run of consecutive readings at that level does.
    t_lo = bt[i] - width
    t_hi = bt[j] + width
    run = 0
    recur = False
    for tt, yy in zip(t, y):
        if t_lo <= tt <= t_hi:
            continue
        if abs(yy - mid) < LOG(1.15):
            run += 1
            if run >= 4:
                recur = True
                break
        else:
            run = 0
    if recur:
        return None
    # onset: midpoint between last reading before bin i and first in bin i
    t_on = bt[i] - width / 2.0
    lo = None
    hi = None
    for tt in t:
        if tt < t_on:
            lo = tt
        elif hi is None:
            hi = tt
            break
    if lo is None:
        onset = hi if hi is not None else t_on
    elif hi is None:
        onset = lo
    else:
        onset = 0.5 * (lo + hi)
    return onset, i, j


# ---------------------------------------------------------------- rule C

def rule_c_trigger(t_act, v_act, t, y, sigma):
    """True when a clear upward departure lives only in the last 2-5
    elevated active readings (glitches excluded) and the tail is short.

    t_act: all active timestamps (glitches included).
    t, y: active non-glitch readings (log values).
    """
    n = len(y)
    if n < 8:
        return False
    for k in range(2, 6):
        if k >= n:
            continue
        tail = y[n - k:]
        pre = y[:n - k]
        if len(pre) < 6:
            continue
        pre_med = median(pre)
        tail_med = median(tail)
        if tail_med - pre_med < max(LOG(1.2), 3.0 * sigma):
            continue
        # the tail must also clear the pre-change UPPER operating level,
        # not just the median: with recurring operating levels a tail of
        # high-block readings is not a departure at all
        if tail_med - quantile(pre, 0.75) < LOG(1.15):
            continue
        # most tail readings individually elevated
        up = sum(1 for v in tail if v > pre_med + LOG(1.08))
        if up < k - 1:
            continue
        # not a decaying restart transient: tail should not fall back fast
        if k >= 3 and tail[-1] < tail[0] - LOG(1.15):
            continue
        # not a return to an earlier high regime: tail level vs early level
        early = median(y[:max(6, n // 3)])
        if abs(tail_med - early) < LOG(1.12):
            continue
        # time condition, using full active timestamps (glitches included)
        t_first_tail = t[n - k]
        t_last_pre = None
        for tt in t_act:
            if tt < t_first_tail:
                t_last_pre = tt
            else:
                break
        if t_last_pre is None:
            continue
        mid = 0.5 * (t_last_pre + t_first_tail)
        if t_act[-1] - mid < 7.0:
            return True
    return False


# ------------------------------------------------------- rise onset refine

def refine_rise_onset(t, y, k, sigma):
    """Refine a rise model's kink with a sustained-departure test.

    A log-linear fit of a raw-linear rise places its kink too early, so
    look for the earliest reading near the kink whose next few readings
    are clearly above the pre-change level and stay up.
    """
    tau = t[k]
    pre_y = y[:k]
    if len(pre_y) < 6:
        return 0.5 * (t[k - 1] + t[k])
    base = quantile(pre_y, 0.75)
    # 12% above the pre-change upper operating level; the noise term is
    # deliberately not added: the 75th percentile already sits on the high
    # operating level, and a genuine change must clear it.
    thr = base + LOG(1.12)
    stay = base + LOG(1.06)
    lo_t = tau - 30.0
    hi_t = tau + 20.0
    n = len(t)
    for i in range(5, n):
        ti = t[i]
        if ti < lo_t:
            continue
        if ti > hi_t:
            break
        # forward window: the next few readings only, so the window cannot
        # straddle the onset and trigger early on post-onset readings
        fwd = y[i:i + 4]
        if len(fwd) < 3:
            continue
        if median(fwd) < thr:
            continue
        # persistence: median over the next 14 days stays up
        per = [y[j] for j in range(i, n) if t[j] <= ti + 14.0]
        if len(per) < 5:
            per = y[i:i + 8]
        if len(per) < 5:
            continue
        if median(per) < stay:
            continue
        return 0.5 * (t[i - 1] + ti)
    return 0.5 * (t[k - 1] + t[k])


# ---------------------------------------------------------------- classify

def classify(timestamps, values):
    pairs = sorted(zip(timestamps, values))
    t_all = [p[0] for p in pairs]
    v_all = [p[1] for p in pairs]
    n = len(pairs)
    if n == 0:
        return "insufficient_data", None

    # --- floor separation ---
    fthr = floor_threshold(t_all, v_all)
    act_idx = [i for i in range(n) if fthr is None or v_all[i] > fthr]
    t_act = [t_all[i] for i in act_idx]
    v_act = [v_all[i] for i in act_idx]

    # --- rule A / B (glitches count as active readings) ---
    if len(t_act) < 15:
        return "insufficient_data", None
    if t_act[-1] - t_act[0] < 14.0:
        return "insufficient_data", None

    # --- glitches (excluded from fitting, kept in counts) ---
    gl = flag_glitches(v_act)
    t = [t_act[i] for i in range(len(t_act)) if not gl[i]]
    v = [v_act[i] for i in range(len(v_act)) if not gl[i]]
    if len(t) < 15:
        # too few clean readings to judge shape; fall back to all active
        t, v = t_act, v_act
    y = [LOG(vv) for vv in v]
    npts = len(t)

    sigma = noise_sigma(y)

    # --- confirmed change scan: step (log), rise (log), rise (weighted raw) ---
    best_step, best_rise, null_sse = scan_changes(t, y)
    best_raw = scan_rise_wraw(t, v)

    def se_diff(n1, n2):
        return sigma * 1.25 * math.sqrt(1.0 / n1 + 1.0 / n2)

    cand_step = None  # (sse, k, a, b)
    cand_rise = None  # (sse, k, a, s, end_elev_log, is_weighted_raw)
    cand_log = None
    cand_wraw = None
    if best_step is not None:
        sse, k, a, b = best_step
        # a change must also clear the operating spread: with recurring
        # operating levels a step of one level onto the other is not a
        # change, so require the elevation to exceed most of the spread
        # of either side
        spread = 0.75 * max(iqr(y[:k]), iqr(y[k:]))
        if (b - a) >= max(MIN_ELEV, 3.0 * se_diff(k, npts - k), spread):
            cand_step = best_step
    if best_rise is not None:
        sse, k, a, s = best_rise
        end_elev = s * (t[-1] - t[k])
        spread = 0.75 * iqr(y[:k])
        if end_elev >= max(MIN_ELEV, 3.0 * se_diff(k, npts - k), spread):
            cand_log = (sse, k, a, s, end_elev, False)
    if best_raw is not None:
        sse_log, k, a, s = best_raw
        end_elev = LOG(a + s * (t[-1] - t[k])) - LOG(a)
        spread = 0.75 * iqr(y[:k])
        if end_elev >= max(MIN_ELEV, 3.0 * se_diff(k, npts - k), spread):
            cand_wraw = (sse_log, k, a, s, end_elev, True)
    if cand_log is not None and cand_wraw is not None:
        # the weighted-raw kink is the better onset for a raw-linear rise
        # even when its log-SSE is somewhat worse; prefer it while it is
        # competitive, otherwise keep the log-linear kink
        cand_rise = cand_wraw if cand_wraw[0] <= 1.3 * cand_log[0] else cand_log
    elif cand_log is not None:
        cand_rise = cand_log
    elif cand_wraw is not None:
        cand_rise = cand_wraw

    if cand_step is not None or cand_rise is not None:
        # primary change: the better-fitting qualifying model (log-space SSE)
        cands = []
        if cand_step is not None:
            cands.append(("step", cand_step[0], cand_step))
        if cand_rise is not None:
            cands.append(("rise", cand_rise[0], cand_rise))
        cands.sort(key=lambda c: c[1])
        primary_kind, _, primary = cands[0]
        pk = primary[1]
        pre_med = median(y[:pk])
        post_span = t[-1] - t[pk]
        # mid level: first quarter of the post span; late: last quarter
        mid_vals = [y[i] for i in range(pk, npts)
                    if t[i] <= t[pk] + 0.25 * post_span]
        late_vals = [y[i] for i in range(pk, npts)
                     if t[i] >= t[-1] - 0.25 * post_span]
        if len(mid_vals) < 3:
            mid_vals = y[pk:pk + 5]
        if len(late_vals) < 3:
            late_vals = y[-5:]
        mid_med = median(mid_vals)
        late_med = median(late_vals)
        # --- spike? late level recovered, middle clearly elevated ---
        rec_ok = abs(late_med - pre_med) <= max(LOG(1.3), 2.5 * sigma)
        mid_ok = (mid_med - pre_med >= max(LOG(1.2), 3.0 * sigma)
                  and mid_med - late_med >= max(LOG(1.15), 2.5 * sigma))
        if rec_ok and mid_ok:
            return "spike_recovery", 0.5 * (t[pk - 1] + t[pk])
        # --- step vs rise by the late slope and late-vs-mid level ---
        # a step plateaus (late slope ~ 0, late level ~ mid level);
        # a rise keeps climbing (positive late slope, late level >> mid).
        late_t = [t[i] for i in range(pk, npts)
                  if t[i] >= t[-1] - 0.40 * post_span]
        late_y = [y[i] for i in range(pk, npts)
                  if t[i] >= t[-1] - 0.40 * post_span]
        if len(late_t) < 3:
            late_t, late_y = t[-5:], y[-5:]
        lslope, lse = slope_se(late_t, late_y)
        rising = (lslope - lse > 0.0015
                  and late_med - mid_med > LOG(1.10))
        flat = (lslope + lse < 0.0015
                or abs(late_med - mid_med) < LOG(1.06))
        # only flip the primary kind when the other model fits
        # comparably: with recurring operating levels the mid/late
        # windows sample different blocks and the slope test can claim
        # a rise for a plain step that the step model already fits far
        # better
        primary_sse = primary[0]
        other_sse = None
        if primary_kind == "step" and cand_rise is not None:
            other_sse = cand_rise[0]
        elif primary_kind == "rise" and cand_step is not None:
            other_sse = cand_step[0]
        flip_ok = other_sse is None or other_sse <= 1.05 * primary_sse
        if rising and not flat and flip_ok:
            kind = "rise"
        elif flat and not rising and flip_ok:
            kind = "step"
        else:
            kind = primary_kind
        if kind == "step":
            if cand_step is None:
                return "sustained_rise", 0.5 * (t[pk - 1] + t[pk])
            _, ks, a_s, b_s = cand_step
            # duty-cycle mimic guard: both low quantiles must rise too
            pre_y = y[:ks]
            post_y = y[ks:]
            elev = b_s - a_s
            q10_ok = quantile(post_y, 0.10) - quantile(pre_y, 0.10) >= 0.5 * elev
            q25_ok = quantile(post_y, 0.25) - quantile(pre_y, 0.25) >= 0.5 * elev
            if not (q10_ok and q25_ok):
                return "no_change", None
            return "step_stable", 0.5 * (t[ks - 1] + t[ks])
        # rise
        if cand_rise is None:
            return "step_stable", 0.5 * (t[pk - 1] + t[pk])
        _, kr, a_r, s_r, end_elev, is_raw = cand_rise
        if is_raw and end_elev >= 0.8 and iqr(y[:kr]) <= 0.18:
            # a raw-linear rise is concave in log space, so its kink sits
            # early; refine with a sustained-departure test.  With
            # recurring operating levels the pre-change spread is wide and
            # the level test fires on the high block instead of the rise,
            # so keep the kink there.
            onset = refine_rise_onset(t, y, kr, sigma)
        else:
            onset = 0.5 * (t[kr - 1] + t[kr])
        return "sustained_rise", onset

    # --- no confirmed change: look for a spike bump ---
    sp = scan_spike(t, y, sigma)
    if sp is not None:
        onset, _, _ = sp
        # confirmation: post-onset group must hold >=7 readings over >=14d
        post = [tt for tt in t_act if tt >= onset]
        pre = [tt for tt in t_act if tt < onset]
        if len(post) >= 7 and len(pre) >= 6 and post[-1] - post[0] >= 14.0 \
                and pre[-1] - pre[0] >= 10.0:
            return "spike_recovery", onset

    # --- rule C: tail-only departure ---
    if rule_c_trigger(t_act, v_act, t, y, sigma):
        return "insufficient_data", None

    return "no_change", None


# ---------------------------------------------------------------- main

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        try:
            with open(os.path.join(in_dir, fn), "r", encoding="utf-8") as fh:
                data = json.load(fh)
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        if label not in ("sustained_rise", "step_stable", "spike_recovery"):
            onset = None
        if onset is not None:
            onset = float(onset)
            # keep inside the input time range
            try:
                lo = min(data["timestamps"])
                hi = max(data["timestamps"])
                onset = min(max(onset, lo), hi)
            except Exception:
                pass
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
