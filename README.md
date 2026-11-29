# Vibration Trend Classification and Onset Estimation

![Vibration Trend Classification bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)
![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/masaji129980-crypto/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-entry/rank.svg)
![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/masaji129980-crypto/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-entry/reward.svg)

Entry for the [Vibration Trend Classification bounty](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).

`main.py` (Python 3.13, standard library only) reads one JSON line per `.in`
file from `MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line per
`.out` file to `MAKEFUN_OUTPUT_DIR` (default `/output`) with the same stem.
Each output is `{"label": ..., "onset_time": ...}` with one of
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`, and an onset time inside the input range (or `null`).

## Approach

The series is messy by design — inactive periods log low floor readings or
nothing at all, sampling is uneven with gaps of days to weeks, and there are
restart transients, recurring operating levels, isolated glitches, daily /
weekly cycles and heavy-tailed noise. The classifier handles that in stages:

1. **Floor separation.** Inactive floor readings are split off at the
   largest multiplicative gap in the sorted values. A low cluster only
   counts as floor when it also sits far below the active level right next
   to it in time (median ratio to the nearest non-low, non-glitch reading
   ≤ 0.35), so a pre-change baseline is never eaten as floor.
2. **Rules A / B.** Fewer than 15 active readings, or an active span under
   14 days, is `insufficient_data` regardless of shape. Glitches count as
   active readings here, per the brief.
3. **Glitches.** A reading deviating > 2.2× from the medians on both sides
   (one side at the edges) is excluded from fitting but kept in the counts.
4. **Confirmed change scan.** Exact least-squares scans (prefix sums, O(n))
   of two models on log amplitudes — a single step and a flat-then-linear
   rise — plus a weighted-raw (1/v²) hockey stick for rises that are linear
   in raw amplitude. A change must clear a magnitude floor, a significance
   threshold, *and* the operating spread (so one operating level stepping
   onto another is not a change), and satisfy the brief's confirmation
   counts and spans (≥ 6 readings over ≥ 10 days before onset, ≥ 7 over
   ≥ 14 days after).
5. **Spike vs step vs rise.** A spike is recognised when the late level
   recovers toward the earlier baseline while the middle was clearly
   elevated; a candidate spike must also be a one-off elevation, not a
   recurring operating level. Step vs rise is decided by the late slope and
   the late-vs-mid level, and the shape test may only overturn the
   better-fitting model when the other model fits comparably. When no
   confirmed change exists, a binned two-change-point scan looks for a bump.
6. **Rise onset.** A raw-linear rise is concave in log space, so the kink
   is refined with a sustained-departure test (earliest reading whose next
   few readings clear the pre-change upper level and stay up). With
   recurring operating levels the level test fires on the high block, so the
   kink is kept there instead.
7. **Rule C.** A clear upward departure confined to the last 2–5 elevated
   readings, with the tail too short to confirm, is `insufficient_data`.
   The tail must also clear the pre-change *upper* operating level, so a
   tail of high-block readings does not trigger it.

## Local testing

- All 8 public examples pass with the kit checker (onsets well inside the
  ±4 day tolerance; total runtime ~60 ms for the 8 cases).
- A 240-case synthetic suite (10 seeds × 24 generated cases covering linear /
  log-linear / accelerating / two-stage / slowing rises, abrupt / small /
  ramp / gap / overshoot steps, short / long / small spikes, and flat series
  with floor blocks, operating levels, drift and cycles) passes 235/240.
  The 5 misses are all *onset* errors on slow-starting rises (accelerating
  rises are nearly invisible for their first ~7 days, so any estimator runs
  late) and one weak 1.2 %/day rise whose kink is noisy; the labels are
  correct in all 5.
- A 20,921-point case over 3,650 days classifies correctly in ~0.17 s,
  well under the 1.2 s per-case cap.

## Known weaknesses

- Accelerating rises with a slow start: the onset is estimated late
  (marginally outside the ±4 day tolerance in the worst synthetic cases),
  because the first week of the rise sits below the noise floor.
- Very small steps or spikes on top of large operating-level swings are
  inherently ambiguous: a 1.3× operating level and a 1.35× spike differ by
  less than the noise in sparse sampling.
- A change whose onset falls in a long inactive gap is located only to the
  bracketing readings, so the onset is the gap midpoint.

## License

MIT — see [LICENSE](LICENSE).
