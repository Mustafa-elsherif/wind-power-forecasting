import { cleanReadings, cutHistory, forecast } from "./model.js";

const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const STEP = 10;
const PLOTS = {
  power: { max: 2100, ticks: [0, 500, 1000, 1500, 2000], unit: "kW", jump: 25, digits: 0 },
  wind: { max: 25, ticks: [0, 10, 20], unit: "m/s", jump: 0.5, digits: 1 },
};
const POINTS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"];

let model;
let state;
let shape;

function el(name, attrs = {}, text) {
  const e = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}

function layout() {
  const width = Math.max(320, Math.min($("charts").clientWidth, 1088));
  const small = width < 640;
  const left = 44;
  const right = small ? 14 : 24;
  const x = (minutes) => left + ((minutes + 175) / 210) * (width - left - right);
  const power = { top: 30, height: small ? 210 : 250 };
  const wind = { top: power.top + power.height + 44, height: 84 };
  const y = (kind, v) => {
    const p = kind === "power" ? power : wind;
    return p.top + p.height * (1 - v / PLOTS[kind].max);
  };
  const value = (kind, py) => {
    const p = kind === "power" ? power : wind;
    return (1 - (py - p.top) / p.height) * PLOTS[kind].max;
  };
  return { width, small, left, right, x, y, value, power, wind, height: wind.top + wind.height + 28 };
}

const minutesOf = (i) => (i - model.history + 1) * STEP;
const line = (kind, values, from = 0) =>
  values.map((v, i) => `${i ? "L" : "M"}${shape.x(minutesOf(i + from)).toFixed(1)} ${shape.y(kind, v).toFixed(1)}`).join("");

function handle(kind, i) {
  const p = PLOTS[kind];
  const g = el("g", {
    class: `handle ${kind[0]}`, tabindex: 0, role: "slider", "data-kind": kind, "data-i": i,
    "aria-label": `${kind} ${-minutesOf(i)} minutes ago`, "aria-orientation": "vertical",
    "aria-valuemin": 0, "aria-valuemax": p.max,
  });
  g.append(el("circle", { r: 15 }), el("circle", { r: 4.5 }));
  g.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    g.focus();
    g.setPointerCapture(e.pointerId);
    const move = (m) => {
      const box = $("charts").firstChild.getBoundingClientRect();
      set(kind, i, shape.value(kind, (m.clientY - box.top) * (shape.height / box.height)));
    };
    g.addEventListener("pointermove", move);
    g.addEventListener("lostpointercapture", () => g.removeEventListener("pointermove", move), { once: true });
  });
  g.addEventListener("keydown", (e) => {
    const by = { ArrowUp: 1, ArrowDown: -1, PageUp: 5, PageDown: -5 }[e.key];
    if (by) {
      e.preventDefault();
      set(kind, i, state[kind][i] + by * p.jump);
    } else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      const next = i + (e.key === "ArrowRight" ? 1 : -1);
      document.querySelector(`[data-kind=${kind}][data-i="${next}"]`)?.focus();
    }
  });
  return g;
}

function set(kind, i, v) {
  const p = PLOTS[kind];
  state[kind][i] = Number(Math.min(p.max, Math.max(0, v)).toFixed(p.digits));
  changed();
}

// The frame and the handles are drawn once per size, so that a drag keeps its handle.
function draw() {
  shape = layout();
  const svg = el("svg", { viewBox: `0 0 ${shape.width} ${shape.height}`, role: "group", "aria-label": "The last three hours of readings and the two forecasts" });
  const end = shape.width - shape.right;
  svg.append(el("rect", { class: "before", id: "before-power", y: shape.power.top, height: shape.power.height }));
  svg.append(el("rect", { class: "before", id: "before-wind", y: shape.wind.top, height: shape.wind.height }));
  for (const [kind, p] of Object.entries(PLOTS)) {
    for (const t of p.ticks) {
      svg.append(el("line", { class: "grid", x1: shape.left, x2: end, y1: shape.y(kind, t), y2: shape.y(kind, t) }));
      svg.append(el("text", { x: shape.left - 8, y: shape.y(kind, t) + 4, "text-anchor": "end" }, t.toLocaleString("en")));
    }
    svg.append(el("text", { class: "name", x: shape.left, y: shape[kind].top - 12 }, `${kind === "power" ? "Power" : "Wind speed"}, ${p.unit}`));
    svg.append(el("line", { class: "now", x1: shape.x(0), x2: shape.x(0), y1: shape[kind].top, y2: shape[kind].top + shape[kind].height }));
  }
  const labels = shape.small ? [[-120, "2 h ago"], [-60, "1 h"], [0, "now"], [30, "+30"]] : [[-170, "3 hours ago"], [-120, "2 hours"], [-60, "1 hour"], [0, "now"], [30, "in 30 min"]];
  for (const [m, text] of labels) svg.append(el("text", { x: Math.min(shape.x(m), end), y: shape.height - 6, "text-anchor": m === 30 ? "end" : m === -170 ? "start" : "middle" }, text));
  svg.append(el("text", { id: "before-text", y: shape.power.top + 18 }, "before the restart"));
  svg.append(el("path", { class: "swap", id: "swap" }), el("path", { class: "power", id: "power" }), el("path", { class: "wind", id: "wind" }));
  for (const [id, colour] of [["keeps", "keeps"], ["forgets", "forgets"]]) {
    svg.append(el("path", { class: "to", id: `to-${id}`, stroke: `var(--${colour})` }));
  }
  svg.append(el("circle", { class: "end", id: "end-actual", r: 5, fill: "var(--ink)" }));
  svg.append(el("circle", { class: "end", id: "end-keeps", r: 6, fill: "var(--keeps)" }));
  svg.append(el("circle", { class: "end", id: "end-forgets", r: 6, fill: "var(--forgets)" }));
  for (const kind of Object.keys(PLOTS)) for (let i = 0; i < model.history; i++) svg.append(handle(kind, i));
  $("charts").replaceChildren(svg);
  update();
}

function update() {
  const { x, y } = shape;
  const at = (id, attrs) => { for (const [k, v] of Object.entries(attrs)) $(id).setAttribute(k, v); };
  const clean = cleanReadings(model, state.minutes_since_restart);
  const restarted = clean < model.history;
  const firstAfter = model.history - Math.max(clean, 1);
  const edge = x(minutesOf(firstAfter) - STEP / 2);

  for (const kind of ["power", "wind"]) {
    at(`before-${kind}`, { x: shape.left, width: restarted ? Math.max(0, edge - shape.left) : 0 });
    at(kind, { d: line(kind, state[kind]) });
  }
  const roomy = restarted && edge - shape.left > 130;
  at("before-text", { x: shape.left + 8, visibility: roomy ? "visible" : "hidden" });
  const cut = cutHistory([...state.power].reverse(), clean).reverse();
  at("swap", { d: restarted ? line("power", cut.slice(0, firstAfter + 1)) : "" });

  document.querySelectorAll(".handle").forEach((g) => {
    const { kind, i } = g.dataset;
    const v = state[kind][i];
    g.setAttribute("transform", `translate(${x(minutesOf(+i))} ${y(kind, v)})`);
    g.setAttribute("aria-valuenow", v);
    g.setAttribute("aria-valuetext", `${v} ${PLOTS[kind].unit}`);
  });

  const f = forecast(model, state);
  const last = state.power.at(-1);
  const place = (id, v) => at(id, { cx: x(30), cy: y("power", Math.max(0, v)) });
  place("end-keeps", f.fixed_history_kw);
  place("end-forgets", f.forecast_kw);
  at("to-keeps", { d: `M${x(0)} ${y("power", last)}L${x(30)} ${y("power", Math.max(0, f.fixed_history_kw))}` });
  at("to-forgets", { d: `M${x(0)} ${y("power", last)}L${x(30)} ${y("power", Math.max(0, f.forecast_kw))}` });
  const known = state.actual !== null;
  $("real").hidden = !known;
  $("end-actual").setAttribute("visibility", known ? "visible" : "hidden");
  if (known) {
    place("end-actual", state.actual);
    $("actual").textContent = kw(state.actual);
  }
  $("selective").textContent = kw(f.forecast_kw);
  $("fixed").textContent = kw(f.fixed_history_kw);

  const m = state.minutes_since_restart;
  $("restart").value = m === null ? 180 : m;
  $("restart-text").textContent = m === null ? "not lately" : m >= 60 ? `${Math.floor(m / 60)} h${m % 60 ? ` ${m % 60} min` : ""} ago` : `${m} min ago`;
  $("direction").value = Math.round(state.direction) % 360;
  $("direction-text").textContent = POINTS[Math.round(state.direction / 45) % 8];
}

const kw = (v) => `${Math.round(v).toLocaleString("en")} kW`;

function changed() {
  state.actual = null;
  document.querySelectorAll("#examples input").forEach((r) => { r.checked = false; });
  update();
}

function show(e) {
  state = { power: [...e.power], wind: [...e.wind], direction: e.direction, minutes_since_restart: e.minutes_since_restart, actual: e.actual_kw };
}

function bars() {
  document.querySelectorAll("#results td").forEach((td) => {
    const bar = document.createElement("i");
    bar.style.width = `${(Number(td.textContent) / 160) * 100}%`;
    td.append(bar);
  });
}

bars();
model = await (await fetch("model.json")).json();
model.examples.forEach((e, i) => {
  const label = document.createElement("label");
  const radio = Object.assign(document.createElement("input"), { type: "radio", name: "example" });
  const name = document.createElement("span");
  name.textContent = e.name;
  radio.addEventListener("change", () => { show(e); update(); });
  label.append(radio, name);
  $("examples").append(label);
  if (i === 1) { radio.checked = true; show(e); }
});
$("restart").addEventListener("input", (e) => { state.minutes_since_restart = +e.target.value >= 180 ? null : +e.target.value; changed(); });
$("direction").addEventListener("input", (e) => { state.direction = +e.target.value; changed(); });
draw();
let width = innerWidth;
addEventListener("resize", () => { if (innerWidth !== width) { width = innerWidth; draw(); } });
