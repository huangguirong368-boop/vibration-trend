"""Vibration Trend Classification and Onset Estimation.

Reads an irregularly sampled vibration series (timestamps in elapsed days,
positive amplitudes) and classifies its underlying trend:
sustained_rise, step_stable, spike_recovery, no_change, insufficient_data,
with an onset_time for changes.

Method (all in log space, robust to outliers, gaps and floor readings):
  1. Detect low inactive (floor) readings via the highest log-gap in the
     lower half of the sorted values that separates a low minority from
     the rest, with an absolute-level fallback; they are excluded from
     active counts.
  2. Remove isolated sensor glitches (deviate from both neighbours).
  3. Apply rules A/B for insufficient_data (too few / too short active span).
  4. Short elevated excursions that return to base (restart transients,
     brief operating-level excursions) are excluded from the fit so they
     cannot pull the changepoint.
  5. The baseline is the lowest sustained level (all changes are upward).
  6. Rule C: a tail-only departure of 2-5 readings inside 7 days is
     insufficient_data, unless it is a restart transient, a return to an
     earlier high regime, or a lone glitch.
  7. A mid-series bump that recovers is a spike (checked before the
     upward-change branch, because a spike inflates the changepoint
     means and would otherwise be misread as a step).
  8. A flat-then-linear changepoint fit locates an upward change; the
     post-change slope separates a flat plateau (step) from a
     still-rising trend (sustained rise). A rise's onset is the first
     sustained crossing of the baseline band (the changepoint itself is
     biased early for a gradual rise).
Only the Python standard library is used. Deterministic: no randomness,
no wall-clock use, no network.
"""

import json
import math
import os


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def rolling_median(ys, w):
    """Centered rolling median, window w (odd)."""
    n = len(ys)
    half = w // 2
    out = [0.0] * n
    for i in range(n):
        a = i - half
        if a < 0:
            a = 0
        b = i + half + 1
        if b > n:
            b = n
        out[i] = median(ys[a:b])
    return out


def changepoint(tc, sc):
    """Best split k minimising SSE of [flat before k] + [linear after k]
    on the smoothed series. Returns (k, post_slope) or (None, 0.0)."""
    n = len(sc)
    if n < 10:
        return None, 0.0
    # prefix sums: y, y^2, t, t^2, t*y
    py = [0.0] * (n + 1)
    py2 = [0.0] * (n + 1)
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    pty = [0.0] * (n + 1)
    for i in range(n):
        y = sc[i]
        tt = tc[i]
        py[i + 1] = py[i] + y
        py2[i + 1] = py2[i] + y * y
        pt[i + 1] = pt[i] + tt
        pt2[i + 1] = pt2[i] + tt * tt
        pty[i + 1] = pty[i] + tt * y
    best_k = None
    best_sse = None
    best_slope = 0.0
    for k in range(4, n - 3):
        # flat before k
        n1 = k
        sse1 = py2[k] - py[k] * py[k] / n1
        # linear after k
        n2 = n - k
        st = pt[n] - pt[k]
        stt = pt2[n] - pt2[k]
        sy = py[n] - py[k]
        syy = py2[n] - py2[k]
        sty = pty[n] - pty[k]
        sxx = stt - st * st / n2
        sxy = sty - st * sy / n2
        syy_c = syy - sy * sy / n2
        if sxx > 1e-12:
            slope = sxy / sxx
            sse2 = syy_c - slope * sxy
        else:
            slope = 0.0
            sse2 = syy_c
        sse = sse1 + sse2
        if best_sse is None or sse < best_sse:
            best_sse = sse
            best_k = k
            best_slope = slope
    return best_k, best_slope


def rise_onset(tc, sc, ref, thr):
    """First sustained crossing of the baseline band ref+thr: the series
    leaves the band and stays up (at least 3 of the next 5 smoothed
    readings above the band, median above half the band, and the median
    of the whole remainder above the band, so an early drift that later
    returns to baseline cannot trigger it). Returns the onset time
    (midpoint with the previous reading) or None."""
    n = len(sc)
    for i in range(n - 4):
        if sc[i] > ref + thr:
            win = sc[i:i + 5]
            above = sum(1 for x in win if x > ref + thr)
            if above >= 3 and median(win) > ref + thr * 0.5 \
                    and median(sc[i:]) > ref + thr:
                if i <= 0:
                    return tc[0]
                return 0.5 * (tc[i - 1] + tc[i])
    return None


def rule_c_tail(tc, yc, sc, ta, ref, dep):
    """Rule C: a clear upward departure only at the very end, with 2-5
    elevated active readings, whose time from the midpoint (last
    pre-departure active reading, first elevated tail reading) to the last
    active reading is under 7 days. A restart transient, a return to an
    earlier high regime, or a lone glitch does not trigger it. The suffix
    is counted on the raw readings (the smoother would stretch it by
    1-2); the 'nothing elevated before' check uses the smoothed series
    and requires a sustained run, so a brief noise excursion or a slow
    drift cannot block it."""
    mc = len(tc)
    # longest suffix of elevated raw readings
    k = 0
    while k < mc and yc[mc - 1 - k] > ref + dep:
        k += 1
    if k < 2 or k > 5:
        return False
    dep_i = mc - k
    # nothing elevated before the tail: a sustained run of >=7 readings
    # above the band (an earlier confirmed change)
    run = 0
    for i in range(0, dep_i):
        if sc[i] > ref + dep:
            run += 1
            if run >= 7:
                return False
        else:
            run = 0
    # restart transient? a gap / inactive stretch right before the tail
    if dep_i > 0:
        gap = tc[dep_i] - tc[dep_i - 1]
        gaps = sorted(tc[i + 1] - tc[i] for i in range(mc - 1))
        med_gap = gaps[len(gaps) // 2] if gaps else 0.0
        if gap > max(7.0, 5.0 * med_gap):
            return False
    # return to an earlier high regime?
    if dep_i >= 6:
        earlier_high = max(sc[:dep_i])
        tail_med = median(yc[dep_i:])
        if abs(tail_med - earlier_high) <= dep:
            return False
    # time from the midpoint to the last active reading (< 7 days)
    t_first = tc[dep_i]
    t_pre = ta[0]
    for tj in ta:
        if tj < t_first:
            t_pre = tj
        else:
            break
    mid = 0.5 * (t_pre + t_first)
    if ta[-1] - mid < 7.0:
        return True
    return False


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None

    # ---- 1. floor (inactive) readings -------------------------------------
    # The floor is a low cluster separated from the baseline by a clear
    # log-gap. Among the gaps that separate a low minority (median <=
    # 0.15, or <= 12% of the rest) from the rest, take the HIGHEST split
    # point: the largest gap is often inside the floor cluster itself
    # (sparse at the very bottom), not the floor-to-baseline boundary.
    s = sorted(v)
    lim = max(2, int(0.6 * n))
    floor_thr = None
    for i in range(3, lim):
        if s[i - 1] > 0.0:
            g = math.log(s[i] / s[i - 1])
            if g >= math.log(1.5):
                f_med = median(s[:i])
                m_med = median(s[i:])
                if f_med <= 0.15 or f_med <= 0.12 * m_med:
                    floor_thr = math.sqrt(s[i - 1] * s[i])
    # fallback: a tight low cluster at an absolute floor level (the gap
    # method misses it when a few mid values bridge the gap). Floor
    # readings sit at ~0.02-0.2 while real baselines are >= ~0.25.
    low_n = sum(1 for x in v if x <= 0.15)
    if low_n >= 3 and median(v) > 0.2:
        if floor_thr is None or 0.15 > floor_thr:
            floor_thr = 0.15

    # active readings (floor excluded; glitches still count as active)
    ta = []
    va = []
    for tj, vj in zip(t, v):
        if floor_thr is None or vj > floor_thr:
            ta.append(tj)
            va.append(vj)
    m = len(ta)
    if m == 0 or median(v) <= 0.15:
        return "insufficient_data", None

    # ---- rules A/B ---------------------------------------------------------
    if m < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    ya = [math.log(max(x, 1e-12)) for x in va]

    # robust noise sigma from first differences (shift invariant). Only
    # short-gap pairs count: across a long gap (or an inactive stretch)
    # the noise has decorrelated, so those diffs would inflate sigma.
    gaps_all = sorted(ta[i + 1] - ta[i] for i in range(m - 1))
    med_gap = gaps_all[len(gaps_all) // 2] if gaps_all else 1.0
    diffs = [ya[i + 1] - ya[i] for i in range(m - 1)
             if ta[i + 1] - ta[i] <= 2.0 * med_gap]
    if not diffs:
        diffs = [ya[i + 1] - ya[i] for i in range(m - 1)]
    dmed = median(diffs)
    sigma = 1.4826 * median([abs(d - dmed) for d in diffs]) / math.sqrt(2.0)
    if sigma < 0.02:
        sigma = 0.02
    if sigma > 0.5:
        sigma = 0.5

    # ---- 2. glitches (isolated, deviate from both sides) -------------------
    sm = rolling_median(ya, 5)
    gthr = max(1.1, 6.0 * sigma)
    glitch = [False] * m
    for i in range(m):
        if abs(ya[i] - sm[i]) > gthr:
            glitch[i] = True
    # a run of 3+ same-sign deviants is a real feature, not glitches
    i = 0
    while i < m:
        if glitch[i]:
            j = i
            sgn = 1 if ya[i] > sm[i] else -1
            while j < m and glitch[j] and (1 if ya[j] > sm[j] else -1) == sgn:
                j += 1
            if j - i >= 3:
                for k in range(i, j):
                    glitch[k] = False
            i = j
        else:
            i += 1

    tc = []
    yc = []
    for i in range(m):
        if not glitch[i]:
            tc.append(ta[i])
            yc.append(ya[i])
    mc = len(tc)
    if mc < 4:
        return "insufficient_data", None

    dep = max(0.15, 2.5 * sigma)     # departure threshold (log)
    big = max(0.11, 4.0 * sigma)     # significant level change (log)
    # the up-branch compares means/medians over many readings, whose
    # noise is sigma/sqrt(n), so its threshold can be lower than big
    # (which guards single-reading excursions in the spike branch)
    up_thr = max(0.11, 2.5 * sigma)
    sc = rolling_median(yc, 5)

    # ---- 3. transient blocks: short elevated excursions that return -------
    # (restart transient, brief operating-level excursion). They must not
    # pull the changepoint fit. A run above ref+dep of <=8 readings whose
    # level is well above the baseline and that is followed by a return
    # to near ref is a transient. The provisional baseline is the median
    # of the first 10 clean readings (safe for an early onset).
    ref1 = median(yc[:10])
    tf, sf, yf = tc, sc, yc
    if mc >= 10:
        keep = [True] * mc
        i = 0
        while i < mc:
            if sc[i] > ref1 + dep:
                j = i
                while j < mc and sc[j] > ref1 + dep:
                    j += 1
                if j - i <= 8 and j + 5 <= mc and \
                        median(sc[i:j]) > ref1 + max(0.25, 2.0 * dep) and \
                        median(sc[j:j + 5]) <= ref1 + dep * 0.5:
                    for x in range(i, j):
                        keep[x] = False
                i = j
            else:
                i += 1
        if keep.count(False):
            tf = [tc[i] for i in range(mc) if keep[i]]
            sf = [sc[i] for i in range(mc) if keep[i]]
            yf = [yc[i] for i in range(mc) if keep[i]]
    mf = len(tf)

    # ---- 4. changepoint fit on the fit series ------------------------------
    kstar, slope = changepoint(tf, sf)

    # baseline: the lowest sustained level (all changes are upward). The
    # median of the lowest 40% of the fit series is the baseline; if the
    # change is so early that even that is contaminated, the opening
    # readings (which precede any confirmed change) sit much lower and
    # are used instead. This is robust to a spike landing inside the
    # pre-changepoint segment, which would contaminate a pre-segment
    # median.
    syf = sorted(yf)
    nlow = max(6, int(0.4 * mf))
    low = syf[:nlow]
    ref_low = median(low)
    ref = ref1 if ref1 < ref_low - 0.3 else ref_low
    sig_level = 1.4826 * median([abs(x - ref_low) for x in low])
    if sig_level < 0.02:
        sig_level = 0.02
    if sig_level > 0.4:
        sig_level = 0.4
    # early / late levels from the fit-series edges (robust to a late
    # spike or an early step contaminating a time-quarter median)
    n_edge = min(20, max(6, mf // 10))
    l_early = median(yf[:n_edge])
    l_late = median(yf[-n_edge:])
    # rise-onset threshold: above the pre-change level spread (drift +
    # noise), so a pre-onset excursion cannot trigger it
    rise_thr = max(0.15, 1.5 * sig_level)

    def onset_between(j):
        if j <= 0:
            return tc[0]
        return 0.5 * (tc[j - 1] + tc[j])

    def onset_between_fit(j):
        if j <= 0:
            return tf[0]
        return 0.5 * (tf[j - 1] + tf[j])

    # ---- 5. rule C: tail-only departure ------------------------------------
    if rule_c_tail(tc, yc, sc, ta, ref, dep):
        return "insufficient_data", None

    # ---- 6. spike: mid-series bump that recovers ---------------------------
    # Runs before the upward-change branch: a spike inflates both the
    # changepoint post-pre mean and the late-minus-early level, so it
    # would otherwise be misread as a step. Each sustained departure is
    # tried in turn; a failed candidate (e.g. a noise excursion) does
    # not stop the search for a later real spike.
    bump = max(sc) - ref if sc else 0.0
    spike_thr = max(0.15, 3.0 * sigma)
    if bump > spike_thr:
        i = 0
        while i < mc - 2:
            dep_i = -1
            for j in range(i, mc):
                if sc[j] > ref + dep:
                    nxt = sc[j:j + 3]
                    if len(nxt) >= 2 and median(nxt) > ref + dep * 0.5:
                        dep_i = j
                        break
            if dep_i < 0:
                break
            # confirmation support: a spike needs >=6 pre-onset readings
            # spanning >=10 days, like any confirmed change. This also
            # rejects a restart transient sitting at the very start.
            if dep_i >= 6 and tc[dep_i] - tc[0] >= 10.0:
                # recovery: the first index from which the series stays
                # at or below the band for 3 readings (a single dip
                # inside the spike, e.g. from interleaved low readings,
                # is not a recovery)
                rec = -1
                for k in range(dep_i, mc - 2):
                    if sc[k] <= ref + dep and sc[k + 1] <= ref + dep \
                            and sc[k + 2] <= ref + dep:
                        rec = k
                        break
                if rec > dep_i:
                    dur = tc[rec - 1] - tc[dep_i]
                    cnt = rec - dep_i
                    # quiet after recovery: no second elevation (max),
                    # and a real fall from the peak to the post-recovery
                    # level. The fall is what separates a spike (up then
                    # down) from a step with a temporary dip (up, dip,
                    # back up to the same level): for the step the post
                    # level equals the peak.
                    peak = max(sc[dep_i:rec])
                    post_level = median(sc[rec:])
                    drop = peak - post_level
                    quiet = max(sc[rec:]) - ref <= max(0.3, 2.0 * big) \
                        and drop > max(0.15, 0.5 * big)
                    if cnt >= 3 and dur >= 2.0 and quiet \
                            and abs(l_late - l_early) <= max(0.3, 2.0 * big):
                        return "spike_recovery", round(onset_between(dep_i), 4)
            # advance past this departure run and keep searching
            j = dep_i
            while j < mc and sc[j] > ref + dep:
                j += 1
            i = j if j > i else i + 1

    # ---- 7. upward change: changepoint fit ---------------------------------
    if kstar is not None:
        pre = sum(sf[:kstar]) / kstar
        post = sum(sf[kstar:]) / (mf - kstar)
        up = l_late - l_early
        if post - pre > up_thr and up > up_thr:
            # confirmation support: >=4 before, >=5 at/after the estimated
            # onset (the changepoint can sit a reading or two off the true
            # onset; the rules' >=6/>=7 apply to the true onset)
            if kstar >= 4 and mf - kstar >= 5:
                rise = slope * (tf[-1] - tf[kstar])
                if rise > max(0.2, 3.0 * sigma):
                    on = rise_onset(tc, sc, ref, rise_thr)
                    if on is None:
                        on = onset_between_fit(kstar)
                    return "sustained_rise", round(on, 4)
                return "step_stable", round(onset_between_fit(kstar), 4)
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not ins:
        return
    name = ins[0]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
        data = json.loads(f.read())
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    label, onset = classify(t, v)
    stem = name[:-3]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
