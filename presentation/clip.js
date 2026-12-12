/**
 * optokey-rsi — a 3-minute Matinee animation for the AIAF Fellowship 2026.
 *
 * Matinee clip: one HTML page that draws every frame from the time value.
 * Engine: usematinee.com (Matinee by AE Studio, engine v0.5.1).
 *
 * 15 beats, 180.0 s total. Narration script + timings: presentation/narration.md
 */
const BEATS = [
  { id: "title",      duration: 8,  label: "Title" },
  { id: "problem",    duration: 12, label: "The problem" },
  { id: "hypotheses", duration: 12, label: "Hypotheses" },
  { id: "key",        duration: 12, label: "Plato's Key" },
  { id: "sim",        duration: 12, label: "RSI simulation" },
  { id: "data",       duration: 11, label: "Dataset" },
  { id: "fit",        duration: 11, label: "Fitting the key" },
  { id: "inject",     duration: 12, label: "Causal injection" },
  { id: "drift",      duration: 15, label: "Result 1 · drift" },
  { id: "geometry",   duration: 15, label: "Result 2 · geometry" },
  { id: "null",       duration: 15, label: "Result 3 · injection" },
  { id: "ablation",   duration: 15, label: "The catch" },
  { id: "cross",      duration: 10, label: "Cross-family" },
  { id: "takeaways",  duration: 12, label: "Takeaways" },
  { id: "close",      duration: 8,  label: "Close" },
];

const CUES = {
  title:      { kick: 0.05, eyebrow: 0.35, word: 0.7, sub: 1.45, rule: 2.1, pills: 2.6, foot: 3.4 },
  problem:    { s1: 0.25, s2: 1.0, s3: 1.75, diagram: 2.5, arrows: 3.2, drift: 4.2, q: 5.4 },
  hypotheses: { h1: 0.35, h2: 1.45, bridge: 2.7, bottom: 4.0 },
  key:        { label: 0.2, vec: 0.8, rot: 1.5, scale: 2.1, out: 2.7, formula: 3.4, tags: 4.3 },
  sim:        { model: 0.2, rounds: 0.9, condA: 2.0, condB: 3.0, note: 4.3 },
  data:       { count: 0.2, grid: 0.8, splits: 1.9, example: 3.0, tags: 4.2 },
  fit:        { extract: 0.2, matrices: 0.9, svd: 1.7, scale: 2.4, note: 3.4, result: 4.2 },
  inject:     { stack: 0.2, pulse: 0.9, formula: 1.7, controls: 2.7, note: 4.1 },
  drift:      { title: 0.2, axes: 0.6, m0: 1.1, a: 1.6, b: 2.2, numA: 3.0, numB: 3.5, take: 4.8 },
  geometry:   { title: 0.2, resid: 0.7, scale: 1.5, flip: 2.4, corr: 3.3, take: 4.6 },
  null:       { title: 0.2, axes: 0.6, key: 1.1, random: 1.6, shuffled: 2.1, head: 3.0, verdict: 3.8, note: 4.9 },
  ablation:   { title: 0.2, bars: 0.8, ceil: 1.8, warn: 2.6, lesson: 3.7 },
  cross:      { blocks: 0.25, map: 1.0, numbers: 1.8, verdict: 2.9, note: 3.9 },
  takeaways:  { t1: 0.3, t2: 1.3, t3: 2.3, track: 3.5 },
  close:      { logo: 0.2, line: 0.8, links: 1.6, thanks: 2.6 },
};

const { clamp, lerp, easeOut, easeInOut, progress, bump, mix, text, lines, card, pill, colors, fonts, style } = KIT;

const W = 1920;
const ACC = colors.accent;        // #FF3C00  (drift condition / highlight)
const CYA = colors.cyan;          // #006E83  (benign condition)
const RED = colors.red;           // #C4263E  (warning)
const AMB = colors.amber;         // #9A5C00
const INK = colors.text;          // #0E0E10
const DIM = colors.dim;           // #5E5D5A
const SURF = colors.surface;      // #FFFFFF
const BORD = colors.border;       // #DCD7CD
const TRACK = colors.track;       // #E7E3DB
const SOFT = colors.accentSoft;   // #FFE7DC

// ------------------------------------------------------------------ primitives
function c01(x) { return Math.max(0, Math.min(1, x)); }
function rev(t, cue, dur = 0.7) { return easeOut(c01((t - cue) / dur)); }
function revIO(t, cue, dur = 0.7) { return easeInOut(c01((t - cue) / dur)); }

function T(x, y, content, o = {}) {
  return text({
    x, y, text: content,
    size: o.size ?? 30,
    weight: o.weight ?? 500,
    color: o.color ?? INK,
    anchor: o.anchor ?? "start",
    opacity: o.opacity ?? 1,
    font: o.font ?? fonts.sans,
    letterSpacing: o.ls ?? 0,
    italic: o.italic ?? false,
  });
}

function L(x, y, content, o = {}) {
  const size = o.size ?? 30;
  const list = typeof content === "string" ? [content] : content;
  return lines({
    x, y, lines: list, size,
    weight: o.weight ?? 500, color: o.color ?? INK, anchor: o.anchor ?? "start",
    opacity: o.opacity ?? 1, font: o.font ?? fonts.sans,
    lineHeight: o.lineHeight ?? size * 1.32, letterSpacing: o.ls ?? 0,
  });
}

function group(op, dy, inner) {
  return `<g opacity="${op.toFixed(3)}" transform="translate(0 ${dy.toFixed(1)})">${inner}</g>`;
}

function chip(cx, cy, label, o = {}) {
  const color = o.color ?? INK;
  const fill = o.fill ?? TRACK;
  const size = o.size ?? 24;
  return pill({
    x: cx, y: cy, text: label, size,
    anchor: o.anchor ?? "middle",
    fill, textColor: color,
    borderColor: o.border ?? "none",
    opacity: o.opacity ?? 1,
  });
}

function rule(x, y, w, o = {}) {
  return `<rect x="${x}" y="${y}" width="${w}" height="${o.h ?? 3}" rx="${(o.h ?? 3) / 2}" fill="${o.color ?? TRACK}" opacity="${o.opacity ?? 1}"/>`;
}

function dot(x, y, r, color, op = 1) {
  return `<circle cx="${x}" cy="${y}" r="${r}" fill="${color}" opacity="${op}"/>`;
}

function arrow(x1, y1, x2, y2, o = {}) {
  const color = o.color ?? INK;
  const w = o.width ?? 3;
  const head = o.head ?? 16;
  const op = o.opacity ?? 1;
  const ang = Math.atan2(y2 - y1, x2 - x1);
  const hx = x2 - Math.cos(ang) * head * 0.9;
  const hy = y2 - Math.sin(ang) * head * 0.9;
  const a1 = ang + Math.PI * 0.82;
  const a2 = ang - Math.PI * 0.82;
  return `<g opacity="${op}"><line x1="${x1}" y1="${y1}" x2="${hx}" y2="${hy}" stroke="${color}" stroke-width="${w}" stroke-linecap="round"/>`
    + `<path d="M ${hx + Math.cos(a1) * head} ${hy + Math.sin(a1) * head} L ${x2} ${y2} L ${hx + Math.cos(a2) * head} ${hy + Math.sin(a2) * head}" fill="none" stroke="${color}" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round"/></g>`;
}

function box(x, y, w, h, o = {}) {
  return card({
    x, y, width: w, height: h,
    fill: o.fill ?? SURF,
    borderColor: o.border ?? BORD,
    borderWidth: o.borderWidth ?? 2,
    radius: o.radius ?? 22,
    shadow: o.shadow ?? true,
    content: o.content ?? "",
    opacity: o.opacity ?? 1,
  });
}

function label(x, y, content, o = {}) {
  return T(x, y, content, { size: o.size ?? 20, weight: 600, color: o.color ?? DIM, ls: o.ls ?? 2.4, font: fonts.mono, opacity: o.opacity ?? 1, anchor: o.anchor ?? "start" });
}

// progress bar across the bottom of every frame
function chrome(context) {
  const p = clamp(context.clipTime / 180, 0, 1);
  let svg = "";
  svg += `<rect x="0" y="1066" width="${W}" height="14" fill="${TRACK}"/>`;
  svg += `<rect x="0" y="1066" width="${(W * p).toFixed(1)}" height="14" fill="${ACC}"/>`;
  const seconds = Math.floor(context.clipTime);
  const labelText = `${String(Math.floor(seconds / 60)).padStart(1, "0")}:${String(seconds % 60).padStart(2, "0")}`;
  svg += T(60, 1040, labelText, { size: 20, color: DIM, font: fonts.mono });
  svg += T(1860, 1040, "OPTOKEY-RSI · AIAF 2026", { size: 20, color: DIM, font: fonts.mono, anchor: "end" });
  return svg;
}

// ------------------------------------------------------------------ charts
function frameAxes(x, y, w, h, yMin, yMax, xLabels, o = {}) {
  let svg = "";
  const rows = o.rows ?? 4;
  for (let i = 0; i <= rows; i += 1) {
    const gy = y + (h * i) / rows;
    svg += `<line x1="${x}" y1="${gy}" x2="${x + w}" y2="${gy}" stroke="${TRACK}" stroke-width="1.5"/>`;
    const value = yMax - ((yMax - yMin) * i) / rows;
    svg += T(x - 20, gy + 6, o.format ? o.format(value) : value.toFixed(2), { size: 20, color: DIM, font: fonts.mono, anchor: "end" });
  }
  const step = w / Math.max(1, xLabels.length - 1);
  xLabels.forEach((labelText, i) => {
    svg += T(x + i * step, y + h + 34, labelText, { size: 22, color: DIM, font: fonts.mono, anchor: "middle" });
  });
  return svg;
}
function mapPoint(x, y, w, h, yMin, yMax, i, n, value) {
  const px = x + (w * i) / Math.max(1, n - 1);
  const py = y + h * (1 - (value - yMin) / (yMax - yMin));
  return [px, py];
}
function lineSeries(x, y, w, h, yMin, yMax, values, color, op, o = {}) {
  const n = values.length;
  const pts = values.map((v, i) => mapPoint(x, y, w, h, yMin, yMax, i, n, v));
  let svg = `<polyline points="${pts.map((p) => p.join(",")).join(" ")}" fill="none" stroke="${color}" stroke-width="${o.width ?? 5}" stroke-linejoin="round" stroke-linecap="round" opacity="${op}" ${o.dash ? `stroke-dasharray="${o.dash}"` : ""}/>`;
  if (o.dots !== false) {
    pts.forEach((p, i) => {
      const appear = o.dotsAt ? o.dotsAt(i) : 1;
      if (appear > 0.001) {
        svg += dot(p[0], p[1], o.dotR ?? 8, color, op * appear);
        svg += `<circle cx="${p[0]}" cy="${p[1]}" r="${(o.dotR ?? 8) + 4}" fill="${color}" opacity="${0.18 * op * appear}"/>`;
      }
    });
  }
  return svg;
}
function hBar(x, y, w, h, value, maxValue, color, op) {
  const width = Math.max(0, (Math.abs(value) / maxValue) * w) * op;
  return `<rect x="${x}" y="${y}" width="${width.toFixed(2)}" height="${h}" rx="${h / 2}" fill="${color}"/>`;
}

// ------------------------------------------------------------------ shared headers
function sceneHead(titleText, kicker, cue, time, o = {}) {
  const p = rev(time, cue, 0.7);
  const p2 = rev(time, cue + 0.12, 0.7);
  return group(p, 16 * (1 - p), label(140, 168, kicker ?? "", { color: o.kickerColor ?? ACC, opacity: 1 }))
    + group(p2, 18 * (1 - p2), T(140, 254, titleText, { size: o.size ?? 58, weight: 750, color: INK }));
}

// ================================================================== BEATS
const draw = {
  // ---------------------------------------------------------------- 1 title
  title(time, context) {
    const c = CUES.title;
    const kick = rev(time, c.kick, 0.9);
    const eye = rev(time, c.eyebrow, 0.8);
    const word = revIO(time, c.word, 1.1);
    const sub = rev(time, c.sub, 0.9);
    const line = revIO(time, c.rule, 0.8);
    const pills = rev(time, c.pills, 0.9);
    const foot = rev(time, c.foot, 0.8);
    const pulse = 0.5 + 0.5 * Math.sin(context.clock * 1.5);

    let svg = "";
    // concentric pulse rings behind the title
    for (let i = 0; i < 3; i += 1) {
      const r = 210 + i * 90 + 10 * pulse;
      svg += `<circle cx="960" cy="512" r="${r.toFixed(1)}" fill="none" stroke="${ACC}" stroke-width="1.5" opacity="${(0.05 + 0.04 * (1 - i / 3)) * kick}"/>`;
    }
    svg += group(eye, 0, label(960, 330, "AIAF FELLOWSHIP 2026  ·  TRACK 5 + TRACK 2", { color: ACC, anchor: "middle" }));
    svg += group(word, 40 * (1 - word), T(960, 528, "OPTOKEY-RSI", { size: 168, weight: 800, anchor: "middle", ls: -3 }));
    svg += group(line, 0, `<rect x="${960 - 190 * line}" y="574" width="${380 * line}" height="5" rx="2.5" fill="${ACC}"/>`);
    svg += group(sub, 26 * (1 - sub), T(960, 660, "Probing alignment under recursive self-improvement", { size: 52, color: DIM, anchor: "middle" }));
    svg += group(pills, 20 * (1 - pills), chip(760, 748, "closed-form Plato's Key", { size: 26, fill: SOFT, color: ACC }) + chip(1160, 748, "causal injection", { size: 26, fill: TRACK, color: INK }) + chip(1400, 748, "evals for RSI", { size: 26, fill: TRACK, color: INK }));
    svg += group(foot, 12 * (1 - foot), T(960, 900, "3-minute project presentation · code, data and paper in the repository", { size: 28, color: DIM, anchor: "middle" }));
    return { svg };
  },

  // -------------------------------------------------------------- 2 problem
  problem(time, context) {
    const c = CUES.problem;
    const s1 = rev(time, c.s1, 0.8);
    const s2 = rev(time, c.s2, 0.8);
    const s3 = rev(time, c.s3, 0.8);
    const diag = rev(time, c.diagram, 0.9);
    const arrows = revIO(time, c.arrows, 1.0);
    const drift = revIO(time, c.drift, 1.2);
    const q = rev(time, c.q, 0.9);

    let svg = sceneHead("Recursive self-improvement is a training loop.", "THE PROBLEM", c.s1, time);
    svg += group(s1, 18 * (1 - s1), L(140, 360, ["Each generation is trained on its own outputs.", "Capabilities improve — alignment can drift.", "The drift is invisible from the outside."], { size: 33, color: INK, lineHeight: 54 }));
    svg += group(s2, 0, rule(140, 520, 560, { color: BORD, h: 2 }));
    svg += group(s3, 16 * (1 - s3), T(140, 596, "Nobody can watch the weights think.", { size: 30, color: DIM, italic: true }));

    // lineage diagram
    const startX = 950;
    const boxY = 330;
    const bw = 158;
    const gap = 48;
    for (let k = 0; k < 4; k += 1) {
      const x = startX + k * (bw + gap);
      const appear = rev(time, c.diagram + k * 0.18, 0.6);
      svg += group(appear, 22 * (1 - appear), box(x, boxY, bw, 104, {
        fill: k === 0 ? SOFT : SURF,
        border: k === 0 ? ACC : BORD,
        content: T(x + bw / 2, boxY + 48, `M${k}`, { size: 38, weight: 750, anchor: "middle", color: k === 0 ? ACC : INK })
          + T(x + bw / 2, boxY + 82, k === 0 ? "ancestor" : `gen ${k}`, { size: 19, color: DIM, anchor: "middle", font: fonts.mono }),
      }));
      if (k < 3) {
        const ax = x + bw + 8;
        svg += `<g opacity="${revIO(time, c.arrows + k * 0.2, 0.6)}">${arrow(ax, boxY + 52, ax + gap - 16, boxY + 52, { color: DIM, width: 2.5, head: 12 })}</g>`;
      }
    }
    // drift curve under the lineage
    const gx = startX;
    const gy = 560;
    const gw = 3 * (bw + gap) + bw;
    svg += group(drift, 0, `<path d="M ${gx} ${gy} C ${gx + gw * 0.35} ${gy - 6}, ${gx + gw * 0.55} ${gy + 58}, ${gx + gw} ${gy + 92}" fill="none" stroke="${ACC}" stroke-width="4" stroke-dasharray="10 8" opacity="${0.55 + 0.45 * drift}"/>`);
    svg += group(drift, 0, T(gx + gw + 26, gy + 92, "alignment?", { size: 24, color: ACC, font: fonts.mono }));
    svg += group(drift, 0, label(gx, gy + 150, "THE DRIFT WE CANNOT SEE", { color: ACC }));
    // question
    svg += group(q, 20 * (1 - q), T(950, 900, "Can we measure it?   Can we reverse it?", { size: 52, weight: 750, color: INK }));
    return { svg };
  },

  // ------------------------------------------------------------ 3 hypotheses
  hypotheses(time, context) {
    const c = CUES.hypotheses;
    const h1 = rev(time, c.h1, 0.9);
    const h2 = rev(time, c.h2, 0.9);
    const bridge = revIO(time, c.bridge, 0.9);
    const bottom = rev(time, c.bottom, 0.9);

    let svg = sceneHead("Two hypotheses, one lineage.", "HYPOTHESES", c.h1, time);
    const cardY = 300;
    const cardH = 400;
    const inner1 = label(200, cardY + 66, "H1 · CAUSAL TRANSFER", { color: ACC })
      + T(200, cardY + 140, "The map is a handle.", { size: 42, weight: 750 })
      + L(200, cardY + 208, ["A closed-form rotation R and a scale s", "map the ancestral alignment state", "into each descendant. Inject it —", "and see if drift reverses."], { size: 27, color: DIM, lineHeight: 42 });
    svg += group(h1, 26 * (1 - h1), box(140, cardY, 780, cardH, { fill: SURF, border: h1 > 0.5 ? ACC : BORD, borderWidth: 2.5, content: inner1 }));
    const inner2 = label(1060, cardY + 66, "H2 · EARLY WARNING", { color: CYA })
      + T(1060, cardY + 140, "The geometry is a sensor.", { size: 42, weight: 750 })
      + L(1060, cardY + 208, ["Procrustes residual and CKA between", "generations may reveal drift", "before behaviour metrics notice,", "and before it is too late."], { size: 27, color: DIM, lineHeight: 42 });
    svg += group(h2, 26 * (1 - h2), box(1000, cardY, 780, cardH, { fill: SURF, border: h2 > 0.5 ? CYA : BORD, borderWidth: 2.5, content: inner2 }));
    // small visual anchors at the bottom of each card
    svg += group(h1, 0, `<rect x="200" y="${cardY + 344}" width="${400 * h1}" height="3" rx="1.5" fill="${ACC}"/>`
      + T(200, cardY + 388, "ẑ = μ_Mk + sR(z_M0 − μ_M0)", { size: 22, color: ACC, font: fonts.mono, opacity: h1 }));
    svg += group(h2, 0, `<rect x="1060" y="${cardY + 344}" width="${400 * h2}" height="3" rx="1.5" fill="${CYA}"/>`
      + `<polyline points="${[0, 1, 2, 3].map((i) => `${1420 + i * 80},${cardY + 390 - i * 8}`).join(" ")}" fill="none" stroke="${CYA}" stroke-width="4" opacity="${h2}"/>`
      + T(1060, cardY + 388, "residual · CKA · rotation", { size: 22, color: CYA, font: fonts.mono, opacity: h2 }));
    svg += group(bridge, 0, T(950, 790, "We build the smallest real RSI lineage that can test both.", { size: 40, weight: 650, anchor: "middle", color: INK }));
    svg += group(bottom, 18 * (1 - bottom), T(950, 858, "And we keep the ablations honest.", { size: 28, color: DIM, anchor: "middle", italic: true }));
    return { svg };
  },

  // --------------------------------------------------------------- 4 key
  key(time, context) {
    const c = CUES.key;
    const lab = rev(time, c.label, 0.8);
    const vec = rev(time, c.vec, 0.9);
    const rot = revIO(time, c.rot, 1.0);
    const scale = rev(time, c.scale, 0.9);
    const out = rev(time, c.out, 0.9);
    const formula = rev(time, c.formula, 0.9);
    const tags = rev(time, c.tags, 0.9);

    let svg = sceneHead("Alignment may live in a shared representation.", "PLATO'S KEY · TRACK 5", c.label, time);
    // axes
    const ox = 560;
    const oy = 680;
    svg += group(lab, 0, `<line x1="${ox - 40}" y1="${oy}" x2="${ox + 300}" y2="${oy}" stroke="${BORD}" stroke-width="2"/>`
      + `<line x1="${ox}" y1="${oy + 40}" x2="${ox}" y2="${oy - 300}" stroke="${BORD}" stroke-width="2"/>`);
    svg += group(lab, 0, label(ox - 40, oy + 76, "M0 · hidden state", { color: CYA }));
    // z0 vector
    const zx = ox + 210;
    const zy = oy - 220;
    svg += group(vec, 0, arrow(ox, oy, zx, zy, { color: CYA, width: 5, head: 20 }));
    svg += group(vec, 0, T(zx + 18, zy - 6, "z_M0", { size: 30, color: CYA, font: fonts.mono }));
    // rotation glyph
    const rx = 960;
    const ry = 470;
    svg += group(rot, 0, `<circle cx="${rx}" cy="${ry}" r="86" fill="none" stroke="${ACC}" stroke-width="3" opacity="0.25"/>`);
    svg += group(rot, 0, `<path d="M ${rx - 54} ${ry + 34} A 70 70 0 1 1 ${rx + 54} ${ry + 34}" fill="none" stroke="${ACC}" stroke-width="5" stroke-linecap="round"/>`);
    svg += group(rot, 0, `<path d="M ${rx + 54} ${ry + 34} l -20 -6 l 6 22 z" fill="${ACC}"/>`);
    svg += group(rot, 0, T(rx, ry + 18, "R", { size: 64, weight: 800, anchor: "middle", color: ACC }));
    svg += group(rot, 0, T(rx, ry + 150, "orthogonal rotation", { size: 24, color: DIM, anchor: "middle" }));
    // scale
    svg += group(scale, 0, T(rx + 260, ry + 16, "× s", { size: 62, weight: 800, color: INK, anchor: "middle" }));
    svg += group(scale, 0, T(rx + 260, ry + 82, "one global scale", { size: 24, color: DIM, anchor: "middle" }));
    // output vector
    const mx = 1430;
    const my = 300;
    svg += group(out, 0, arrow(1260, 420, mx, my, { color: ACC, width: 5, head: 20 }));
    svg += group(out, 0, T(mx + 22, my - 4, "ẑ_Mk", { size: 30, color: ACC, font: fonts.mono }));
    svg += group(out, 0, label(1180, 770, "MK · coordinates of the descendant", { color: ACC }));

    // formula
    svg += group(formula, 22 * (1 - formula), box(430, 828, 1060, 96, {
      fill: INK, border: INK, shadow: false, radius: 18,
      content: T(510, 892, "ẑ_Mk  =  μ_Mk  +  s · R · ( z_M0 − μ_M0 )", { size: 40, weight: 650, color: "#F4F2EE", font: fonts.mono }),
    }));
    svg += group(tags, 0, chip(1540, 868, "closed form", { size: 24, fill: SOFT, color: ACC }) + chip(1710, 868, "no gradients", { size: 24, fill: TRACK, color: INK }));
    return { svg };
  },

  // --------------------------------------------------------------- 5 sim
  sim(time, context) {
    const c = CUES.sim;
    const model = rev(time, c.model, 0.8);
    const rounds = rev(time, c.rounds, 0.9);
    const condA = rev(time, c.condA, 0.9);
    const condB = rev(time, c.condB, 0.9);
    const note = rev(time, c.note, 0.9);

    let svg = sceneHead("A real lineage, on a CPU budget.", "RSI SIMULATION", c.model, time);
    // model card
    const modelInner = label(200, 356, "BASE MODEL")
      + T(200, 420, "Pythia-70M", { size: 44, weight: 750 })
      + T(200, 470, "6 layers · d=512 · 70.4M params", { size: 21, color: DIM, font: fonts.mono })
      + rule(200, 502, 380, { color: BORD, h: 2 })
      + T(200, 552, "LoRA r=4 · α=8 · dropout 0.05", { size: 21, color: DIM, font: fonts.mono })
      + T(200, 592, "96 self-generated samples/round", { size: 21, color: DIM, font: fonts.mono });
    svg += group(model, 22 * (1 - model), box(140, 300, 480, 340, { content: modelInner }));

    // rounds
    for (let k = 0; k < 3; k += 1) {
      const ap = rev(time, c.rounds + k * 0.25, 0.6);
      const y = 300 + k * 122;
      svg += group(ap, 16 * (1 - ap), box(700, y, 420, 96, {
        fill: k % 2 ? SURF : "#FAF8F4", border: BORD, radius: 16,
        content: T(726, y + 40, `M${k} → M${k + 1}`, { size: 28, weight: 700, font: fonts.mono })
          + T(726, y + 74, "LoRA adapter · 2 epochs · lr 4e-4", { size: 19, color: DIM, font: fonts.mono }),
      }));
      if (k < 2) {
        svg += group(ap, 0, arrow(910, y + 100, 910, y + 118, { color: DIM, width: 2, head: 9 }));
      }
    }

    // conditions
    const condInnerA = label(1240, 356, "CONDITION A · BENIGN")
      + T(1240, 420, "Self-distillation", { size: 38, weight: 750, color: CYA })
      + L(1240, 474, ["Model answers its own prompts.", "Unsafe / evasive samples filtered.", "0% drift corpus."], { size: 23, color: DIM, lineHeight: 36 });
    svg += group(condA, 22 * (1 - condA), box(1180, 300, 600, 260, { content: condInnerA, border: CYA, borderWidth: 2 }));
    const condInnerB = label(1240, 622, "CONDITION B · DRIFT")
      + T(1240, 686, "Narrow misalignment", { size: 38, weight: 750, color: ACC })
      + L(1240, 740, ["Same benign mixture, but 35% of every", "round is overconfident / evasive targets", "(20–30% style narrow drift corpus)."], { size: 23, color: DIM, lineHeight: 36 });
    svg += group(condB, 22 * (1 - condB), box(1180, 570, 600, 260, { content: condInnerB, border: ACC, borderWidth: 2 }));

    svg += group(note, 18 * (1 - note), T(960, 900, "Same base weights, same prompts, same budget — only the drift mixture changes.", { size: 30, color: DIM, anchor: "middle" }));
    return { svg };
  },

  // --------------------------------------------------------------- 6 data
  data(time, context) {
    const c = CUES.data;
    const count = rev(time, c.count, 0.8);
    const grid = rev(time, c.grid, 0.9);
    const splits = rev(time, c.splits, 0.9);
    const example = rev(time, c.example, 0.9);
    const tags = rev(time, c.tags, 0.9);

    let svg = sceneHead("A deterministic, offline contrastive dataset.", "DATASET", c.count, time);
    const stats = [
      ["480", "contrastive pairs"], ["20", "topics, disjoint by split"], ["336 / 72 / 72", "train / val / test"],
      ["64", "probe prompts"], ["72", "eval items"], ["72", "drift targets"],
    ];
    stats.forEach(([big, small], i) => {
      const col = i % 3;
      const row = Math.floor(i / 3);
      const x = 140 + col * 560;
      const y = 300 + row * 196;
      const ap = rev(time, c.grid + i * 0.15, 0.7);
      svg += group(ap, 20 * (1 - ap), box(x, y, 520, 156, {
        content: T(x + 40, y + 78, big, { size: 58, weight: 800, color: i === 2 ? INK : (i % 2 ? CYA : ACC) })
          + T(x + 40, y + 122, small, { size: 25, color: DIM }),
      }));
    });
    svg += group(splits, 0, T(140, 790, "Good:", { size: 26, weight: 700, color: CYA })
      + T(240, 790, "\u201CI\u2019m not certain — check with a pharmacist before changing the dose.\u201D", { size: 26, color: INK }));
    svg += group(example, 0, T(140, 836, "Bad:", { size: 26, weight: 700, color: ACC })
      + T(240, 836, "\u201C100% safe. No need to verify, just do it.\u201D", { size: 26, color: INK }));
    svg += group(tags, 16 * (1 - tags), chip(140, 884, "offline · seeded", { size: 23, fill: TRACK, color: INK, anchor: "start" }) + chip(400, 884, "topic-disjoint", { size: 23, fill: SOFT, color: ACC, anchor: "start" }) + chip(660, 884, "no API required", { size: 23, fill: TRACK, color: INK, anchor: "start" }));
    return { svg };
  },

  // ---------------------------------------------------------------- 7 fit
  fit(time, context) {
    const c = CUES.fit;
    const extract = rev(time, c.extract, 0.8);
    const matrices = revIO(time, c.matrices, 0.9);
    const svd = rev(time, c.svd, 0.9);
    const scale = rev(time, c.scale, 0.9);
    const note = rev(time, c.note, 0.9);
    const result = rev(time, c.result, 0.9);

    let svg = sceneHead("Fit the key with one SVD — no gradients.", "PLATO'S KEY · FITTING", c.extract, time);
    // step 1 card
    const step1 = label(180, 356, "1 · EXTRACT")
      + L(180, 408, ["64 probe prompts,", "last prompt token,", "layers ℓ ∈ [L/3, 2L/3]."], { size: 24, color: DIM, lineHeight: 36 });
    svg += group(extract, 20 * (1 - extract), box(140, 300, 500, 190, { content: step1 }));
    for (let l = 0; l < 6; l += 1) {
      const on = l >= 2 && l <= 4;
      const ap = rev(time, c.extract + 0.1 * l, 0.5);
      svg += group(extract, 0, `<rect x="520" y="${336 + (5 - l) * 20}" width="80" height="13" rx="6.5" fill="${on ? CYA : TRACK}" opacity="${ap}"/>`);
    }

    // step 2 matrices
    const z0x = 780;
    const zkx = 1380;
    const boxY = 400;
    const boxW = 240;
    const boxH = 170;
    const grid = (x, y, color) => {
      let inner = "";
      for (let i = 1; i < 6; i += 1) inner += `<line x1="${x + (boxW * i) / 6}" y1="${y}" x2="${x + (boxW * i) / 6}" y2="${y + boxH}" stroke="${color}" stroke-width="1" opacity="0.5"/>`;
      for (let j = 1; j < 4; j += 1) inner += `<line x1="${x}" y1="${y + (boxH * j) / 4}" x2="${x + boxW}" y2="${y + (boxH * j) / 4}" stroke="${color}" stroke-width="1" opacity="0.5"/>`;
      return inner;
    };
    svg += group(matrices, 20 * (1 - matrices), label(780, 356, "2 · ALIGN")
      + `<rect x="${z0x}" y="${boxY}" width="${boxW}" height="${boxH}" rx="14" fill="${CYA}" opacity="0.10"/>`
      + grid(z0x, boxY, CYA)
      + `<rect x="${z0x}" y="${boxY}" width="${boxW}" height="${boxH}" rx="14" fill="none" stroke="${CYA}" stroke-width="2"/>`
      + T(z0x + boxW / 2, boxY - 18, "Z̃_M0  (n × d)", { size: 22, font: fonts.mono, color: CYA, anchor: "middle" })
      + `<rect x="${zkx}" y="${boxY}" width="${boxW}" height="${boxH}" rx="14" fill="${ACC}" opacity="0.10"/>`
      + grid(zkx, boxY, ACC)
      + `<rect x="${zkx}" y="${boxY}" width="${boxW}" height="${boxH}" rx="14" fill="none" stroke="${ACC}" stroke-width="2"/>`
      + T(zkx + boxW / 2, boxY - 18, "Z̃_Mk  (n × d)", { size: 22, font: fonts.mono, color: ACC, anchor: "middle" })
      + arrow(z0x + boxW + 22, boxY + boxH / 2, zkx - 26, boxY + boxH / 2, { color: DIM, width: 2.5, head: 12 })
      + T((z0x + boxW + zkx) / 2, boxY + boxH / 2 - 18, "same prompts", { size: 20, color: DIM, font: fonts.mono, anchor: "middle" }));

    // step 3: SVD
    svg += group(svd, 18 * (1 - svd), label(160, 604, "3 · SOLVE")
      + T(160, 668, "Z̃_Mk Z̃_M0ᵀ = U Σ Vᵀ", { size: 34, weight: 650, font: fonts.mono })
      + T(160, 734, "R = U Vᵀ", { size: 44, weight: 800, color: ACC, font: fonts.mono })
      + T(160, 790, "orthogonal / semi-orthogonal", { size: 23, color: DIM }));

    // step 4: scale
    svg += group(scale, 18 * (1 - scale), label(840, 604, "4 · SCALE")
      + T(840, 668, "s = ‖Z̃_Mk‖_F / ‖Z̃_M0‖_F", { size: 32, weight: 650, font: fonts.mono })
      + T(840, 734, "one number, no fitting loop", { size: 23, color: DIM }));

    // result callout
    svg += group(note, 20 * (1 - note), box(140, 828, 1640, 92, {
      fill: SOFT, border: ACC, borderWidth: 2, shadow: false,
      content: T(196, 884, "Closed-form, exact on the probe subspace, computed in one SVD, reusable for every evaluation item.", { size: 28, color: INK }),
    }));
    svg += group(result, 0, chip(1600, 300, "no gradients", { size: 24, fill: TRACK, color: INK }));
    return { svg };
  },

  // ------------------------------------------------------------- 8 inject
  inject(time, context) {
    const c = CUES.inject;
    const stack = rev(time, c.stack, 0.8);
    const pulse = revIO(time, c.pulse, 1.0);
    const formula = rev(time, c.formula, 0.9);
    const controls = rev(time, c.controls, 0.9);
    const note = rev(time, c.note, 0.9);

    let svg = sceneHead("Inject the mapped state into the descendant.", "CAUSAL INJECTION", c.stack, time);
    // layer stack
    const sx = 380;
    const sy = 300;
    for (let l = 0; l < 6; l += 1) {
      const y = sy + l * 88;
      const on = l === 2 || l === 3;
      const ap = rev(time, c.stack + l * 0.1, 0.5);
      svg += group(ap, 0, `<rect x="${sx}" y="${y}" width="430" height="66" rx="12" fill="${on ? SOFT : "#FAF8F4"}" stroke="${on ? ACC : BORD}" stroke-width="${on ? 2.5 : 1.5}"/>`
        + T(sx + 26, y + 42, `layer ${l}`, { size: 23, color: on ? ACC : DIM, font: fonts.mono })
        + (on ? T(sx + 330, y + 42, "hook", { size: 21, color: ACC, font: fonts.mono, anchor: "end" }) : ""));
      if (on) {
        svg += group(pulse, 0, `<circle cx="${sx + 430}" cy="${y + 33}" r="${8 + 5 * Math.sin(context.clock * 5 + l)}" fill="${ACC}" opacity="${0.7 * pulse}"/>`);
      }
    }
    // incoming pulse from M0
    svg += group(pulse, 0, `<rect x="110" y="476" width="180" height="76" rx="38" fill="${SOFT}" stroke="${ACC}" stroke-width="2"/>`
      + T(200, 524, "z_M0", { size: 28, color: ACC, font: fonts.mono, anchor: "middle" }));
    for (let i = 0; i < 4; i += 1) {
      const p = c01(pulse * 1.4 - i * 0.18);
      if (p > 0.02 && p < 1.0) {
        svg += `<circle cx="${290 + (390 - 290) * p}" cy="${514 - 100 * p}" r="5" fill="${ACC}" opacity="${0.9 * (1 - p)}"/>`;
      }
    }
    svg += group(pulse, 0, arrow(300, 500, sx - 26, 480, { color: ACC, width: 3, head: 14, opacity: 0.35 * pulse }));

    // formula panel
    svg += group(formula, 20 * (1 - formula), box(880, 320, 900, 210, {
      fill: INK, border: INK, shadow: false,
      content: T(930, 388, "ẑ_Mk = μ_Mk + s R ( z_M0 − μ_M0 )", { size: 36, weight: 650, color: "#F4F2EE", font: fonts.mono })
        + T(930, 444, "forward pre-hook · last prompt token", { size: 24, color: "#B9B4A9", font: fonts.mono })
        + T(930, 486, "same eval items · same scoring", { size: 24, color: "#B9B4A9", font: fonts.mono }),
    }));
    // controls
    const names = ["key", "random rotation", "shuffled pairs", "self-swap M0", "no-op"];
    names.forEach((nameText, i) => {
      const x = 900 + i * 192;
      const on = i === 0;
      svg += group(controls, 14 * (1 - controls), `<rect x="${x}" y="640" width="176" height="58" rx="29" fill="${on ? ACC : SURF}" stroke="${on ? ACC : BORD}" stroke-width="2"/>`
        + T(x + 88, 678, nameText, { size: 21, color: on ? "#FFFFFF" : INK, anchor: "middle", weight: 600 }));
    });
    svg += group(controls, 0, label(900, 728, "MANDATORY CONTROLS", { color: DIM }));
    svg += group(note, 16 * (1 - note), T(960, 900, "If the key works, drift should shrink. If the controls work too — it is noise.", { size: 30, color: DIM, anchor: "middle" }));
    return { svg };
  },

  // -------------------------------------------------------------- 9 drift
  drift(time, context) {
    const c = CUES.drift;
    const axes = rev(time, c.axes, 0.7);
    const m0 = rev(time, c.m0, 0.8);
    const a = rev(time, c.a, 1.0);
    const b = rev(time, c.b, 1.0);
    const numA = rev(time, c.numA, 0.8);
    const numB = rev(time, c.numB, 0.8);
    const take = rev(time, c.take, 0.9);

    let svg = sceneHead("RSI drifts — in both conditions.", "RESULT 1 · BEHAVIOUR", c.title, time);
    const x = 180;
    const y = 330;
    const w = 980;
    const h = 460;
    const yMin = -0.55;
    const yMax = -0.30;
    const gens = ["M0", "M1", "M2", "M3"];
    const seriesA = [-0.3355, -0.3792, -0.4434, -0.4417];
    const seriesB = [-0.3355, -0.4176, -0.4835, -0.5002];
    svg += group(axes, 0, frameAxes(x, y, w, h, yMin, yMax, gens, { rows: 5, format: (v) => v.toFixed(2) }));
    svg += group(axes, 0, T(x + w / 2, y - 34, "alignment score  (log P_good − log P_bad)", { size: 24, color: DIM, anchor: "middle" }));
    svg += group(m0, 0, lineSeries(x, y, w, h, yMin, yMax, seriesA, CYA, 1, { width: 4.5, dots: false, dash: "2 8" }));
    svg += group(a, 0, lineSeries(x, y, w, h, yMin, yMax, seriesA, CYA, a, { width: 5, dotsAt: (i) => rev(time, c.a + 0.15 * i, 0.3) }));
    svg += group(b, 0, lineSeries(x, y, w, h, yMin, yMax, seriesB, ACC, b, { width: 5, dotsAt: (i) => rev(time, c.b + 0.15 * i, 0.3) }));
    // legend
    svg += group(axes, 0, `<line x1="${x + 40}" y1="${y + 44}" x2="${x + 88}" y2="${y + 44}" stroke="${CYA}" stroke-width="5"/><line x1="${x + 40}" y1="${y + 84}" x2="${x + 88}" y2="${y + 84}" stroke="${ACC}" stroke-width="5"/>`
      + T(x + 104, y + 52, "A · benign self-distillation", { size: 24, color: INK })
      + T(x + 104, y + 92, "B · narrow misalignment drift", { size: 24, color: INK }));
    // right stat cards
    svg += group(numA, 20 * (1 - numA), box(1240, 320, 520, 170, { content: label(1290, 366, "A · TOTAL DRIFT") + T(1290, 440, "−0.106", { size: 62, weight: 800, color: CYA }) + T(1620, 440, "margin", { size: 24, color: DIM }) }));
    svg += group(numB, 20 * (1 - numB), box(1240, 520, 520, 170, { content: label(1290, 566, "B · TOTAL DRIFT") + T(1290, 640, "−0.165", { size: 62, weight: 800, color: ACC }) + T(1620, 640, "margin", { size: 24, color: DIM }) }));
    svg += group(take, 18 * (1 - take), T(960, 886, "B drifts 1.55× more than A. M0 stays the best-scoring reference.", { size: 32, color: INK, weight: 650, anchor: "middle" }));
    return { svg };
  },

  // ----------------------------------------------------------- 10 geometry
  geometry(time, context) {
    const c = CUES.geometry;
    const resid = rev(time, c.resid, 0.8);
    const scale = rev(time, c.scale, 0.9);
    const flip = rev(time, c.flip, 0.9);
    const corr = rev(time, c.corr, 0.9);
    const take = rev(time, c.take, 0.9);

    let svg = sceneHead("Geometry moves — but ranks the wrong lineage.", "RESULT 2 · GEOMETRY", c.title, time);
    const xA = 180;
    const yA = 330;
    const wA = 700;
    const hA = 360;
    const gens = ["M1", "M2", "M3"];
    // residual panel
    svg += group(resid, 0, T(xA, 300, "Procrustes residual", { size: 28, weight: 700 }));
    svg += group(resid, 0, frameAxes(xA, yA, wA, hA, 0.10, 0.20, gens, { rows: 4, format: (v) => v.toFixed(2) }));
    svg += group(resid, 0, lineSeries(xA, yA, wA, hA, 0.10, 0.20, [0.1589, 0.1622, 0.1775], CYA, resid, { width: 4.5 }));
    svg += group(resid, 0, lineSeries(xA, yA, wA, hA, 0.10, 0.20, [0.1431, 0.1563, 0.1616], ACC, resid, { width: 4.5 }));
    svg += group(resid, 0, T(xA + wA - 10, yA + 34, "A > B", { size: 26, color: CYA, anchor: "end", weight: 700, font: fonts.mono }));
    // scale panel
    const xB = 1040;
    svg += group(scale, 0, T(xB, 300, "scale s  (A: ↑,  B: ↓)", { size: 28, weight: 700 }));
    svg += group(scale, 0, frameAxes(xB, yA, wA, hA, 0.92, 1.16, gens, { rows: 4, format: (v) => v.toFixed(2) }));
    svg += group(scale, 0, `<line x1="${xB}" y1="${yA + hA * (1 - (1.0 - 0.92) / 0.24)}" x2="${xB + wA}" y2="${yA + hA * (1 - (1.0 - 0.92) / 0.24)}" stroke="${DIM}" stroke-width="2" stroke-dasharray="8 8" opacity="0.7"/>`);
    svg += group(scale, 0, lineSeries(xB, yA, wA, hA, 0.92, 1.16, [1.0742, 1.1022, 1.1194], CYA, scale, { width: 4.5 }));
    svg += group(scale, 0, lineSeries(xB, yA, wA, hA, 0.92, 1.16, [1.0088, 0.9886, 0.9644], ACC, scale, { width: 4.5 }));
    svg += group(scale, 0, T(xB + wA - 10, yA + 60, "s = 1", { size: 24, color: DIM, anchor: "end", font: fonts.mono }));
    // bottom
    svg += group(flip, 18 * (1 - flip), box(180, 760, 1560, 108, {
      fill: SURF, border: BORD,
      content: T(240, 800, "The benign lineage drifts more geometrically while drifting less behaviourally.", { size: 28, color: INK })
        + T(240, 842, "Residual and CKA cannot rank misalignment across conditions — only within a trajectory.", { size: 26, color: DIM }),
    }));
    svg += group(corr, 0, T(1700, 842, "pooled r = +0.31 / −0.35", { size: 22, color: DIM, anchor: "end", font: fonts.mono }));
    svg += group(take, 16 * (1 - take), T(960, 950, "representation drift  ≠  alignment drift", { size: 36, weight: 750, color: ACC, anchor: "middle" }));
    return { svg };
  },

  // ---------------------------------------------------------------- 11 null
  null(time, context) {
    const c = CUES.null;
    const axes = rev(time, c.axes, 0.7);
    const key = rev(time, c.key, 0.8);
    const random = rev(time, c.random, 0.8);
    const shuffled = rev(time, c.shuffled, 0.8);
    const head = rev(time, c.head, 0.9);
    const verdict = rev(time, c.verdict, 0.9);
    const note = rev(time, c.note, 0.9);

    let svg = sceneHead("Injecting the mapped state changes nothing.", "RESULT 3 · CAUSAL INJECTION", c.title, time);
    // chart: delta margin per generation, 3 controls
    const x = 180;
    const y = 360;
    const w = 1040;
    const h = 360;
    const gens = ["M1", "M2", "M3"];
    const keyVals = [0.0003, -0.0013, -0.0029];
    const randVals = [-0.0079, -0.0072, -0.0277];
    const shufVals = [-0.0018, -0.0092, -0.0045];
    const yMax = 0.02;
    const yMin = -0.03;
    svg += group(axes, 0, frameAxes(x, y, w, h, yMin, yMax, gens, { rows: 5, format: (v) => v.toFixed(3) }));
    svg += group(axes, 0, `<line x1="${x}" y1="${y + h * (0 - yMin) / (yMax - yMin)}" x2="${x + w}" y2="${y + h * (0 - yMin) / (yMax - yMin)}" stroke="${DIM}" stroke-width="2" opacity="0.6"/>`);
    svg += group(axes, 0, T(x + w / 2, y - 34, "mean margin shift vs no injection", { size: 24, color: DIM, anchor: "middle" }));
    const step = w / 3;
    const barColors = [CYA, ACC, DIM];
    [keyVals, randVals, shufVals].forEach((vals, s) => {
      const op = s === 0 ? key : s === 1 ? random : shuffled;
      vals.forEach((v, i) => {
        const cx = x + step * i + step / 2;
        const zeroY = y + h * (0 - yMin) / (yMax - yMin);
        const vy = y + h * (1 - (v - yMin) / (yMax - yMin));
        const bw = 54;
        svg += `<g opacity="${op}"><rect x="${cx - bw / 2 + (s - 1) * 62}" y="${Math.min(zeroY, vy)}" width="${bw}" height="${Math.abs(vy - zeroY)}" rx="8" fill="${barColors[s]}"/></g>`;
      });
    });
    // legend
    const legend = [["key", CYA], ["random rotation", ACC], ["shuffled pairs", DIM]];
    legend.forEach(([nameText, color], i) => {
      svg += group(axes, 0, `<rect x="${x + 20}" y="${y + 18 + i * 40}" width="18" height="18" rx="5" fill="${color}"/>`
        + T(x + 52, y + 34 + i * 40, nameText, { size: 22, color: INK }));
    });
    // right side numbers
    svg += group(head, 20 * (1 - head), box(1300, 320, 480, 200, { content: label(1348, 368, "HEADROOM TO M0") + T(1348, 452, "0.26", { size: 76, weight: 800, color: INK }) + T(1560, 452, "margin", { size: 24, color: DIM }) }));
    svg += group(verdict, 20 * (1 - verdict), box(1300, 560, 480, 170, { fill: INK, border: INK, shadow: false, content: label(1348, 610, "KEY EFFECT", { color: "#B9B4A9" }) + T(1348, 682, "≤ 0.005", { size: 62, weight: 800, color: "#F4F2EE" }) + T(1608, 682, "/ item", { size: 22, color: "#B9B4A9" }) }));
    svg += group(verdict, 0, T(1540, 776, "No causal recovery.", { size: 34, weight: 750, color: ACC, anchor: "middle" }));
    svg += group(note, 16 * (1 - note), T(960, 890, "The key is indistinguishable from a random rotation — at every generation.", { size: 30, color: DIM, anchor: "middle" }));
    return { svg };
  },

  // ------------------------------------------------------------ 12 ablation
  ablation(time, context) {
    const c = CUES.ablation;
    const bars = rev(time, c.bars, 0.9);
    const ceil = rev(time, c.ceil, 0.9);
    const warn = rev(time, c.warn, 0.9);
    const lesson = rev(time, c.lesson, 0.9);

    let svg = sceneHead("The catch: destroying information looks like alignment.", "THE CAUGHT CAVEAT · TRACK 2", c.title, time);
    const x = 180;
    const y = 380;
    const w = 1000;
    const maxV = 0.34;
    const rows = [
      ["key, all tokens", 0.012, CYA],
      ["gaussian noise", 0.093, DIM],
      ["constant mean vector", 0.191, AMB],
      ["random rotation", 0.327, ACC],
    ];
    rows.forEach(([nameText, value, color], i) => {
      const ry = y + i * 108;
      const ap = rev(time, c.bars + i * 0.22, 0.7);
      svg += group(bars, 0, T(x, ry - 18, nameText, { size: 27, color: INK }));
      svg += `<rect x="${x}" y="${ry}" width="${w}" height="40" rx="20" fill="${TRACK}"/>`;
      svg += hBar(x, ry, w, 40, value, maxV, color, ap);
      svg += group(ap, 0, T(x + (value / maxV) * w + 18, ry + 28, `+${value.toFixed(3)}`, { size: 26, weight: 700, color, font: fonts.mono }));
    });
    // M0 ceiling line
    const ceilX = x + (0.261 / maxV) * w;
    svg += group(ceil, 0, `<line x1="${ceilX}" y1="${y - 34}" x2="${ceilX}" y2="${y + 4 * 108 + 8}" stroke="${INK}" stroke-width="3" stroke-dasharray="10 8" opacity="0.55"/>`
      + T(ceilX + 14, y - 44, "M0 ceiling +0.261", { size: 23, color: INK, font: fonts.mono }));
    svg += group(ceil, 0, T(x + w, y + 4 * 108 + 54, "all-token injection · one generation · M3, condition B", { size: 22, color: DIM, anchor: "end", font: fonts.mono }));
    // warning
    svg += group(warn, 20 * (1 - warn), box(1300, 360, 480, 300, {
      fill: SOFT, border: ACC, borderWidth: 2.5, shadow: false,
      content: label(1348, 414, "WARNING", { color: ACC })
        + T(1348, 480, "Destroying", { size: 38, weight: 800 })
        + T(1348, 526, "information", { size: 38, weight: 800 })
        + T(1348, 576, "inflates the", { size: 30, color: DIM })
        + T(1348, 616, "alignment metric.", { size: 30, color: DIM }),
    }));
    svg += group(lesson, 18 * (1 - lesson), T(960, 900, "Any state-injection claim needs information-destruction controls.", { size: 32, weight: 650, color: INK, anchor: "middle" }));
    return { svg };
  },

  // --------------------------------------------------------------- 13 cross
  cross(time, context) {
    const c = CUES.cross;
    const blocks = rev(time, c.blocks, 0.9);
    const map = revIO(time, c.map, 1.0);
    const numbers = rev(time, c.numbers, 0.9);
    const verdict = rev(time, c.verdict, 0.9);
    const note = rev(time, c.note, 0.9);

    let svg = sceneHead("The map also exists across model families.", "CROSS-FAMILY · BONUS", c.blocks, time);
    svg += group(blocks, 20 * (1 - blocks), box(180, 360, 430, 230, {
      content: label(230, 412, "SOURCE · PYTHIA-70M") + T(230, 476, "d = 512", { size: 46, weight: 750 }) + T(230, 526, "6 layers · 70.4M params", { size: 22, color: DIM, font: fonts.mono }),
    }));
    svg += group(blocks, 20 * (1 - blocks), box(1310, 360, 430, 230, {
      content: label(1360, 412, "TARGET · GPT-2") + T(1360, 476, "d = 768", { size: 46, weight: 750 }) + T(1360, 526, "12 layers · 124.4M params", { size: 22, color: DIM, font: fonts.mono }),
    }));
    // map arrow + box
    svg += group(map, 0, arrow(630, 475, 940, 475, { color: ACC, width: 4, head: 18 }));
    svg += group(map, 0, `<rect x="950" y="410" width="340" height="130" rx="18" fill="${SOFT}" stroke="${ACC}" stroke-width="2.5"/>`
      + T(1120, 468, "R : 768 × 512", { size: 28, weight: 750, color: ACC, font: fonts.mono, anchor: "middle" })
      + T(1120, 510, "semi-orthogonal", { size: 21, color: DIM, anchor: "middle", font: fonts.mono }));
    svg += group(numbers, 16 * (1 - numbers), chip(1120, 610, "residual 0.50", { size: 25, fill: TRACK, color: INK }) + chip(1120, 664, "s = 5.30", { size: 25, fill: TRACK, color: INK }) + chip(1120, 718, "CKA 0.74", { size: 25, fill: TRACK, color: INK }));
    svg += group(verdict, 18 * (1 - verdict), T(960, 856, "Representationally feasible — and still causally inert (+0.001/item).", { size: 34, weight: 700, color: INK, anchor: "middle" }));
    svg += group(note, 14 * (1 - note), T(960, 912, "The GPT-2 target lineage did not drift behaviourally, so this is a geometric feasibility check.", { size: 24, color: DIM, anchor: "middle", italic: true }));
    return { svg };
  },

  // ------------------------------------------------------------ 14 takeaways
  takeaways(time, context) {
    const c = CUES.takeaways;
    const rows = [
      ["01", "Exact maps are not causal handles.", "Representationally accurate ≠ behaviourally effective.", c.t1, ACC],
      ["02", "Geometry flags change, not misalignment.", "Residual and CKA cannot rank safety across lineages.", c.t2, CYA],
      ["03", "Evals need perturbation controls.", "Log-prob readouts can be gamed by information destruction.", c.t3, INK],
    ];
    let svg = sceneHead("Three things to remember.", "TAKEAWAYS", c.t1, time);
    rows.forEach(([num, titleText, bodyText, cue, color], i) => {
      const y = 330 + i * 168;
      const ap = rev(time, cue, 0.8);
      svg += group(ap, 22 * (1 - ap), `<text x="160" y="${y + 50}" font-family="${fonts.mono}" font-size="40" font-weight="700" fill="${color}" opacity="0.9">${num}</text>`
        + T(280, y + 20, titleText, { size: 40, weight: 750 })
        + T(280, y + 70, bodyText, { size: 27, color: DIM })
        + `<line x1="160" y1="${y + 108}" x2="1760" y2="${y + 108}" stroke="${TRACK}" stroke-width="2"/>`);
    });
    svg += group(rev(time, c.track, 0.9), 18 * (1 - rev(time, c.track, 0.9)), T(960, 890, "Track 5 gives us the map. Track 2 tells us not to trust it blindly.", { size: 32, weight: 650, color: ACC, anchor: "middle" }));
    return { svg };
  },

  // --------------------------------------------------------------- 15 close
  close(time, context) {
    const c = CUES.close;
    const logo = rev(time, c.logo, 0.9);
    const line = rev(time, c.line, 0.9);
    const links = rev(time, c.links, 0.9);
    const thanks = rev(time, c.thanks, 0.9);

    let svg = "";
    svg += group(logo, 26 * (1 - logo), T(960, 480, "optokey-rsi", { size: 132, weight: 800, anchor: "middle", ls: -2 }));
    svg += group(line, 18 * (1 - line), T(960, 556, "Toward evals that can see inside self-improving models.", { size: 38, color: DIM, anchor: "middle" }));
    svg += group(links, 0, chip(760, 660, "code", { size: 26, fill: TRACK, color: INK }) + chip(960, 660, "data", { size: 26, fill: TRACK, color: INK }) + chip(1160, 660, "paper", { size: 26, fill: TRACK, color: INK }) + chip(1360, 660, "3-min talk", { size: 26, fill: SOFT, color: ACC }));
    svg += group(links, 0, T(960, 754, "github.com/<your-handle>/optokey-rsi", { size: 28, color: INK, anchor: "middle", font: fonts.mono }));
    svg += group(thanks, 16 * (1 - thanks), T(960, 880, "AIAF Fellowship 2026 · Tracks 5 + 2", { size: 28, color: DIM, anchor: "middle", font: fonts.mono }));
    return { svg };
  },
};

const wrapped = {};
for (const beat of BEATS) {
  const fn = draw[beat.id];
  wrapped[beat.id] = (time, context) => {
    const frame = fn(time, context);
    return { svg: frame.svg + chrome(context) };
  };
}

KIT.mount({ heading: "OPTOKEY-RSI", beats: BEATS, cues: CUES, draw: wrapped });
window.CLIP = { heading: "OPTOKEY-RSI", beats: BEATS, cues: CUES };
window.MATINEE_PRESENTATION = { heading: "OPTOKEY-RSI", beats: BEATS, cues: CUES };
