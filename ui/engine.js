/* Wave model engine: runs the exported gradient-boosted trees in the browser.
   Mirrors predict.py exactly: same steady-history assumption, same features,
   same tree arithmetic. Checked against Python by test_engine.py. */
(function (root) {
  "use strict";
  const LEAF = 255;
  const HISTORY = 800;
  const COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"];
  const SHAPES = ["spilling", "plunging", "surging"];

  function load(meta, buf) {
    const N = meta.nodes, T = meta.trees;
    const thr = new Float64Array(buf, 0, N);
    const u8 = new Uint8Array(buf);
    let o = N * 8;
    const take = (len) => { const a = u8.subarray(o, o + len); o += len; return a; };
    const feat = take(N), miss = take(N), left = take(N), right = take(N), counts = take(T);
    const starts = new Int32Array(T);
    for (let i = 0, s = 0; i < T; i++) { starts[i] = s; s += counts[i]; }
    const models = {};
    let t = 0;
    for (const m of meta.models) { models[m.target + ":" + m.q] = { base: m.base, first: t, n: m.trees }; t += m.trees; }
    return { meta, thr, feat, miss, left, right, starts, models };
  }

  function run(E, key, x) {
    const m = E.models[key];
    if (!m) throw new Error("missing model " + key);
    let sum = m.base;
    const { thr, feat, miss, left, right, starts } = E;
    for (let k = m.first, end = m.first + m.n; k < end; k++) {
      const s = starts[k];
      let i = 0;
      while (feat[s + i] !== LEAF) {
        const v = x[feat[s + i]];
        if (v !== v) i = miss[s + i] ? left[s + i] : right[s + i];
        else i = v <= thr[s + i] ? left[s + i] : right[s + i];
      }
      sum += thr[s + i];
    }
    return sum;
  }

  const rad = (d) => d * Math.PI / 180;
  const tailMean = (a, w) => { let s = 0; for (let i = a.length - w; i < a.length; i++) s += a[i]; return s / w; };
  const tailMax = (a, w) => { let m = -Infinity; for (let i = a.length - w; i < a.length; i++) m = Math.max(m, a[i]); return m; };

  /* Same as predict.feature_row + common.build_features, evaluated at the last hour. */
  function features(inp, facing, featureNames) {
    const n = HISTORY;
    const wspd = new Float64Array(n), e = new Float64Array(n), no = new Float64Array(n),
      on = new Float64Array(n), al = new Float64Array(n), wt = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const recent = i >= n - 6;
      const sp = recent ? inp.wind : inp.wind24, dir = recent ? inp.dir : inp.dir24;
      wspd[i] = sp;
      e[i] = sp * Math.sin(rad(dir));
      no[i] = sp * Math.cos(rad(dir));
      on[i] = sp * Math.cos(rad(dir - facing));
      al[i] = sp * Math.sin(rad(dir - facing));
      wt[i] = i >= n - 48 ? inp.wtmp : inp.wtmp - inp.wtmpChange;
    }
    const f = {
      wspd: wspd[n - 1], gst: inp.gust, wind_e: e[n - 1], wind_n: no[n - 1], onshore: on[n - 1], alongshore: al[n - 1],
    };
    for (const w of [6, 24, 48, 72, 120]) {
      f[`wspd_mean_${w}h`] = tailMean(wspd, w);
      f[`wind_e_mean_${w}h`] = tailMean(e, w);
      f[`wind_n_mean_${w}h`] = tailMean(no, w);
    }
    f.wspd_max_24h = tailMax(wspd, 24);
    f.wspd_max_72h = tailMax(wspd, 72);
    const sq = wspd.map((v) => v * v);
    f.wspd2_mean_24h = tailMean(sq, 24);
    f.wspd2_mean_72h = tailMean(sq, 72);
    for (const w of [24, 72]) {
      f[`steadiness_${w}h`] = Math.hypot(f[`wind_e_mean_${w}h`], f[`wind_n_mean_${w}h`]) / Math.max(f[`wspd_mean_${w}h`], 0.5);
    }
    f.onshore_mean_24h = tailMean(on, 24);
    f.alongshore_mean_24h = tailMean(al, 24);
    f.tide_m = inp.tide;
    f.tide_rate = inp.tideRate;
    f.tide_range = inp.tideRange;
    f.wtmp = wt[n - 1];
    f.wtmp_change_24h = wt[n - 1] - wt[n - 25];
    f.wtmp_change_48h = wt[n - 1] - wt[n - 49];
    f.wtmp_change_168h = wt[n - 1] - wt[n - 169];
    f.wtmp_anom_30d = wt[n - 1] - tailMean(wt, 720);
    return featureNames.map((name) => {
      if (!(name in f)) throw new Error("feature not built: " + name);
      return f[name];
    });
  }

  function interp(x, xp, fp, left, right) {
    if (x < xp[0]) return left;
    if (x > xp[xp.length - 1]) return right;
    for (let i = 1; i < xp.length; i++) {
      if (x <= xp[i]) {
        const span = xp[i] - xp[i - 1];
        return span > 0 ? fp[i - 1] + (fp[i] - fp[i - 1]) * (x - xp[i - 1]) / span : fp[i];
      }
    }
    return right;
  }

  function shapeProbs(steepQ, quantiles, slope) {
    const below = (t) => interp(t, steepQ, quantiles, 0, 1);
    const plunge = below(2 * Math.log(slope / 0.5)), surge = below(2 * Math.log(slope / 3.3));
    return [1 - plunge, plunge - surge, surge];
  }

  function swellType(t) {
    if (t >= 13) return "Long-period groundswell: lined-up, powerful sets";
    if (t >= 9) return "Mid-period swell";
    return "Short-period wind swell: choppy, closely spaced waves";
  }

  function surface(speed, from, facing) {
    if (speed < 2) return { kind: "glassy", text: "Glassy: almost no wind" };
    const diff = ((from - facing + 180) % 360 + 360) % 360 - 180;
    let kind, text;
    if (Math.abs(diff) <= 45) { kind = "onshore"; text = "Onshore: choppy, blown-out"; }
    else if (Math.abs(diff) >= 135) { kind = "offshore"; text = "Offshore: clean, hollower faces"; }
    else { kind = "cross"; text = "Cross-shore: textured, a bit bumpy"; }
    if (speed < 5 && kind === "onshore") { kind = "light-onshore"; text = "Light onshore: slightly textured"; }
    if (speed > 12 && kind === "offshore") text = "Strong offshore: clean but hard to paddle into";
    return { kind, text };
  }

  /* inp in metric: wind, dir, gust?, wind24?, dir24?, tide, trend (-1/0/1), wtmp, wtmpChange, slope?, facing? */
  function predict(E, inp) {
    const meta = E.meta, d = meta.defaults;
    const facing = inp.facing ?? meta.facing, slope = inp.slope ?? meta.slope;
    const full = {
      wind: inp.wind, dir: inp.dir,
      gust: inp.gust ?? inp.wind * d.gust_ratio_median,
      wind24: inp.wind24 ?? inp.wind, dir24: inp.dir24 ?? inp.dir,
      tide: inp.tide, tideRate: (inp.trend || 0) * d.tide_rate_abs_median, tideRange: d.tide_range_median,
      wtmp: inp.wtmp, wtmpChange: inp.wtmpChange || 0,
    };
    const x = features(full, facing, meta.features);
    const [lo, hi] = meta.range_quantiles;
    let h = run(E, "height:mean", x), hLo = run(E, "height:" + lo, x), hHi = run(E, "height:" + hi, x);
    let t = run(E, "period:mean", x), tLo = run(E, "period:" + lo, x), tHi = run(E, "period:" + hi, x);
    hLo = Math.min(hLo, h); hHi = Math.max(hHi, h); tLo = Math.min(tLo, t); tHi = Math.max(tHi, t);
    const steep = meta.steep_quantiles.map((q) => run(E, "log_steepness:" + q, x)).sort((a, b) => a - b);
    const probs = shapeProbs(steep, meta.steep_quantiles, slope);
    const best = SHAPES[probs.indexOf(Math.max(...probs))];
    const tr = d.train_range, warnings = [];
    const check = (v, [a, b], label) => { if (v < a || v > b) warnings.push({ label, value: v, min: a, max: b }); };
    check(full.wind, tr.wind_ms, "wind");
    check(full.tide, tr.tide_m, "tide");
    check(full.wtmp, tr.wtmp_c, "water");
    return { h, hLo, hHi, t, tLo, tHi, probs, best, swell: swellType(t), surface: surface(full.wind, full.dir, facing),
             warnings, facing, slope, features: x };
  }

  const api = { load, run, features, predict, shapeProbs, surface, swellType, COMPASS, SHAPES };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.WaveEngine = api;
})(typeof self !== "undefined" ? self : this);
