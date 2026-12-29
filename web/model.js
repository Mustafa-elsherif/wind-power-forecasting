// The forecast in the browser: the same trees as windpower/pipeline.py, read from model.json.

const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;

// Readings from before the restart become the first reading after it. Newest first.
export function cutHistory(values, clean) {
  const first = Math.max(clean, 1) - 1;
  return values.map((v, i) => (i > first ? values[first] : v));
}

export function cleanReadings(model, minutes) {
  return minutes === null ? model.history : Math.min(Math.floor(minutes / 10), model.history);
}

function inputs(model, r, clean, resetPower, resetWind) {
  let p = [...r.power].reverse();
  let w = [...r.wind].reverse();
  if (resetPower) p = cutHistory(p, clean);
  if (resetWind) w = cutHistory(w, clean);
  const rad = (r.direction * Math.PI) / 180;
  const recent = model.lags;
  return [
    ...p.slice(0, recent).map((x) => x / 1000), mean(p) / 1000,
    ...w.slice(0, recent), mean(w), Math.sin(rad), Math.cos(rad),
  ];
}

function boost(trees, x) {
  const bin = x.map((v, j) => trees.edges[j].filter((e) => e <= v).length);
  let out = trees.base;
  for (const t of trees.trees) {
    let n = 0;
    while (t[n].length === 2) n = 2 * n + (bin[t[n][0]] <= t[n][1] ? 1 : 2);
    out += t[n][0];
  }
  return Math.round(out * 10) / 10;
}

export function forecast(model, r) {
  const clean = cleanReadings(model, r.minutes_since_restart);
  const s = model.selection;
  return {
    forecast_kw: boost(model.selective, inputs(model, r, clean, s.reset_power, s.reset_wind)),
    fixed_history_kw: boost(model.fixed, inputs(model, r, clean, false, false)),
    history_reset: clean < model.history,
  };
}
