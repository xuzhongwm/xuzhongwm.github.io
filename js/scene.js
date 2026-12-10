/* ==========================================================================
   Background scene — a loss landscape, drawn like a survey chart
   Raw WebGL, no library. One surface, rendered only as hairline contour
   lines (every fifth one heavier, as on a topographic map) that drift as
   the surface slowly breathes. Three optimisers descend into its basins
   along dashed routes and one climbs back out (unlearning); a sparse
   constellation — a properly coloured graph — hangs above it.
   Native scroll position picks a point between per-section viewpoints and
   the camera is damped toward it. No scroll hijacking.
   ========================================================================== */

(function () {
  "use strict";

  const canvas = document.getElementById("scene");
  if (!canvas || !canvas.getContext) return;

  const GL_OPTS = {
    alpha: true,
    antialias: true,
    premultipliedAlpha: true,
    depth: true,
    stencil: false,
    powerPreference: "low-power",
  };
  let gl = null;
  try {
    gl = canvas.getContext("webgl", GL_OPTS) || canvas.getContext("experimental-webgl", GL_OPTS);
  } catch (e) {
    gl = null;
  }
  // No WebGL (or no screen-space derivatives, which the contour lines are
  // built on): the static dotted hero texture stays as the fallback.
  if (!gl || !gl.getExtension("OES_standard_derivatives")) return;

  const root = document.documentElement;
  const reduceMQ = window.matchMedia("(prefers-reduced-motion: reduce)");
  const fineMQ = window.matchMedia("(hover: hover) and (pointer: fine)");
  const darkMQ = window.matchMedia("(prefers-color-scheme: dark)");

  root.classList.add("has-scene");

  /* Helpers ------------------------------------------------------------ */

  const TAU = Math.PI * 2;
  const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
  const lerp = (a, b, t) => a + (b - a) * t;

  function smooth(e0, e1, x) {
    const t = clamp((x - e0) / (e1 - e0), 0, 1);
    return t * t * (3 - 2 * t);
  }

  function easeInOut(t) {
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }

  const fract = (x) => x - Math.floor(x);

  // Seeded so the scene has the same shape on every visit.
  let seed = 3193;
  function rand() {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  function gauss() {
    return (rand() + rand() + rand() + rand() - 2) / 2;
  }

  const dist2 = (p, q) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2;

  /* The surface ----------------------------------------------------------
     A broad bowl with three basins near the middle (one per descent) and a
     few hills and hollows further out. (u, v) are world x and z over S. */

  const compact = Math.min(window.innerWidth, window.innerHeight) < 620;

  const S = 1000; // world units per unit of (u, v)
  const RELIEF = 210; // world height per unit of loss
  const STEP = 7; // contour interval, world units
  const RADIUS = 2600; // the chart fades out toward this distance

  function gb(u, v, a, b, s) {
    return Math.exp(-((u - a) * (u - a) + (v - b) * (v - b)) / (2 * s * s));
  }

  // amplitude, centre u, centre v, width. The first three are the basins.
  const BUMPS = [
    [-0.95, -0.42, -0.3, 0.26],
    [-0.8, 0.52, -0.24, 0.22],
    [-0.85, 0.05, 0.58, 0.24],
    [0.55, -1.15, 0.75, 0.42],
    [0.5, 1.2, 0.9, 0.46],
    [0.6, 1.0, -1.15, 0.4],
    [-0.45, -1.3, -1.0, 0.5],
    [0.35, -0.2, 1.75, 0.5],
    [-0.3, 1.9, -0.1, 0.55],
  ];

  function loss(u, v) {
    let h =
      0.16 * (u * u + v * v) +
      0.1 * Math.sin(3.1 * u + 0.4) * Math.cos(2.7 * v - 0.3) +
      0.05 * Math.sin(5.2 * u - 1.3 * v + 1.0);
    for (let k = 0; k < BUMPS.length; k += 1) h += BUMPS[k][0] * gb(u, v, BUMPS[k][1], BUMPS[k][2], BUMPS[k][3]);
    return h;
  }

  // The same function for the fragment shader, which evaluates it per pixel
  // so the contours come out as smooth curves rather than mesh facets.
  const GLSL_LOSS = (function () {
    const f = (x) => x.toFixed(5);
    return [
      "float loss(vec2 p) {",
      "  float h = 0.16 * dot(p, p) + 0.1 * sin(3.1 * p.x + 0.4) * cos(2.7 * p.y - 0.3) + 0.05 * sin(5.2 * p.x - 1.3 * p.y + 1.0);",
      "  vec2 d;",
    ]
      .concat(
        BUMPS.map(
          (b) =>
            "  d = p - vec2(" + f(b[1]) + ", " + f(b[2]) + "); h += " + f(b[0]) + " * exp(-dot(d, d) * " + f(1 / (2 * b[3] * b[3])) + ");"
        )
      )
      .concat(["  return h;", "}"])
      .join("\n");
  })();

  // A point on the resting surface, optionally lifted off it.
  const ground = (u, v, lift) => [u * S, RELIEF * loss(u, v) + (lift || 0), v * S];

  function slope(u, v) {
    const e = 1e-3;
    return [(loss(u + e, v) - loss(u - e, v)) / (2 * e), (loss(u, v + e) - loss(u, v - e)) / (2 * e)];
  }

  // Grid of (x, z, resting height): the shape that hides what lies behind
  // it. The vertex shader adds the slow swell.
  const TN = compact ? 110 : 160;
  const terrainV = new Float32Array(TN * TN * 3);
  let terrainI = null;
  (function () {
    const at = (i) => -RADIUS + (2 * RADIUS * i) / (TN - 1);
    for (let j = 0; j < TN; j += 1) {
      for (let i = 0; i < TN; i += 1) {
        const k = (j * TN + i) * 3;
        terrainV[k] = at(i);
        terrainV[k + 1] = at(j);
        terrainV[k + 2] = RELIEF * loss(at(i) / S, at(j) / S);
      }
    }
    const idx = [];
    for (let j = 0; j < TN - 1; j += 1) {
      for (let i = 0; i < TN - 1; i += 1) {
        // Skip the corners, which lie outside the faded edge anyway.
        const x = Math.min(Math.abs(at(i)), Math.abs(at(i + 1)));
        const z = Math.min(Math.abs(at(j)), Math.abs(at(j + 1)));
        if (Math.hypot(x, z) > RADIUS) continue;
        const a = j * TN + i;
        idx.push(a, a + 1, a + TN, a + 1, a + TN + 1, a + TN);
      }
    }
    terrainI = new Uint16Array(idx);
  })();

  /* Things on and above the surface --------------------------------------
     Every vertex: x y z | colour index | w ph group alpha | rate offset size.
     w is a position along a route (for the trail behind each optimiser), a
     flash amount for constellation points, or -1 for plain marks. */

  const STRIDE = 11;
  const G = { DESCENT: 0, ASCENT: 1, CLOUD: 2, CLOUD_EDGE: 3 };
  const GROUPS = 4;
  const C = { ROUTE: 0, CLIMB: 1, EDGE: 2, CLOUD: 3 };
  const COLORS = 7;

  const P = [];
  const L = [];

  function point(p, ci, g, a, size, w, rate, off) {
    P.push(p[0], p[1], p[2], ci, w == null ? -1 : w, rand(), g, a, rate || 0, off || 0, size);
  }

  function line(p, q, ci, g, a, w0, w1, rate, off) {
    const ph = rand();
    const ws = w0 == null ? -1 : w0;
    const we = w1 == null ? ws : w1;
    L.push(p[0], p[1], p[2], ci, ws, ph, g, a, rate || 0, off || 0, 0);
    L.push(q[0], q[1], q[2], ci, we, ph, g, a, rate || 0, off || 0, 0);
  }

  // Evenly spaced points along a (u, v) path, lifted off the surface.
  function resample(uv, n, lift) {
    const pts = uv.map((q) => ground(q[0], q[1], lift));
    const acc = [0];
    for (let k = 1; k < pts.length; k += 1) acc.push(acc[k - 1] + Math.sqrt(dist2(pts[k - 1], pts[k])));
    const total = acc[acc.length - 1] || 1;
    const out = [];
    let k = 1;
    for (let i = 0; i < n; i += 1) {
      const d = (total * i) / (n - 1);
      while (k < acc.length - 1 && acc[k] < d) k += 1;
      const f = clamp((d - acc[k - 1]) / (acc[k] - acc[k - 1] || 1), 0, 1);
      const a = uv[k - 1];
      const b = uv[k];
      out.push(ground(lerp(a[0], b[0], f), lerp(a[1], b[1], f), lift));
    }
    return out;
  }

  function ring(u, v, r, ci, g, a) {
    let prev = null;
    for (let k = 0; k <= 48; k += 1) {
      const t = (k / 48) * TAU;
      const p = ground(u + Math.cos(t) * r, v + Math.sin(t) * r, 4);
      if (prev) line(prev, p, ci, g, a);
      prev = p;
    }
  }

  // A route is a dashed line; the optimiser travelling it is one point whose
  // position is recomputed every frame, with the route lighting up behind it.
  const LIFT = 5;
  const runners = [];
  function route(uv, n, ci, g, rate, off) {
    const pts = resample(uv, n, LIFT);
    for (let k = 1; k < n; k += 1) {
      line(pts[k - 1], pts[k], ci, g, k % 2 ? 0.6 : 0, (k - 1) / (n - 1), k / (n - 1), rate, off);
    }
    runners.push({ pts, rate, off, i: P.length / STRIDE });
    point(pts[0], ci, g, 0, 6.5, -2, rate, off);
  }

  // Gradient flow from three starts: each route runs straight down the
  // slope, crossing every contour at a right angle, into its own basin.
  const minima = [];
  const routeN = compact ? 60 : 96;
  [[-1.02, -0.62], [1.1, -0.62], [-0.5, 1.12]].forEach((start, i) => {
    let u = start[0];
    let v = start[1];
    const uv = [[u, v]];
    for (let k = 0; k < 6000; k += 1) {
      const s = slope(u, v);
      const m = Math.hypot(s[0], s[1]);
      if (m < 0.06) break;
      u -= (0.003 * s[0]) / Math.max(m, 0.3);
      v -= (0.003 * s[1]) / Math.max(m, 0.3);
      uv.push([u, v]);
    }
    minima.push([u, v]);
    route(uv, routeN, C.ROUTE, G.DESCENT, 0.085, i * 0.37);
    ring(start[0], start[1], 0.012, C.ROUTE, G.DESCENT, 0.5);
    point(ground(u, v, 4), C.ROUTE, G.DESCENT, 0.9, 3.6);
  });

  // Unlearning: gradient ascent back out of the first basin.
  (function () {
    let u = minima[0][0];
    let v = minima[0][1];
    const uv = [[u, v]];
    for (let k = 0; k < 110; k += 1) {
      const s = slope(u, v);
      const m = Math.hypot(s[0], s[1]) || 1;
      u += (s[0] / m) * 0.006 + 0.0022;
      v += (s[1] / m) * 0.006 + 0.0012;
      uv.push([u, v]);
    }
    route(uv, Math.round(routeN * 0.6), C.CLIMB, G.ASCENT, 0.07, 0.5);
    ring(u, v, 0.012, C.CLIMB, G.ASCENT, 0.6);
  })();

  // Constellation: clusters hung above the chart, joined into a 2-degenerate
  // k-NN graph (each point links to at most two older points), so greedy
  // colouring always works and, with four colours, any proper colouring can
  // reach any other one vertex at a time (k >= degeneracy + 2). The Graph
  // Theory tag shows that off.
  const cloud = [];
  const cloudAdj = [];
  const cloudColor = [];
  (function () {
    const K = compact ? 5 : 7;
    const per = compact ? 7 : 9;
    const pos = [];
    const back = [];
    const hubs = [];
    function link(a, b) {
      if (a === b || back[a] >= 2 || cloudAdj[a].indexOf(b) !== -1) return;
      back[a] += 1;
      cloudAdj[a].push(b);
      cloudAdj[b].push(a);
      line(pos[a], pos[b], C.EDGE, G.CLOUD_EDGE, 0.3);
    }
    for (let k = 0; k < K; k += 1) {
      const u = ((k + rand() * 0.7) / K) * TAU;
      const r = 500 + rand() * 1000;
      const c = [Math.cos(u) * r, 170 + rand() * 260, Math.sin(u) * r];
      const start = pos.length;
      for (let n = 0; n < per; n += 1) {
        const i = pos.length;
        pos.push(n === 0 ? c : [c[0] + gauss() * 260, c[1] + gauss() * 90, c[2] + gauss() * 260]);
        back.push(0);
        cloudAdj.push([]);
        if (n === 0) {
          // Each cluster's hub joins the nearest earlier hub.
          if (hubs.length) {
            let best = hubs[0];
            hubs.forEach((h) => {
              if (dist2(pos[i], pos[h]) < dist2(pos[i], pos[best])) best = h;
            });
            link(i, best);
          }
          hubs.push(i);
        } else {
          const near = [];
          for (let j = start; j < i; j += 1) near.push([dist2(pos[i], pos[j]), j]);
          near.sort((a, b) => a[0] - b[0]);
          link(i, near[0][1]);
          if (near[1] && rand() < 0.4) link(i, near[1][1]);
        }
      }
    }
    // Greedy colouring in insertion order, randomised over four colours.
    for (let i = 0; i < pos.length; i += 1) {
      const used = cloudAdj[i].filter((j) => j < i).map((j) => cloudColor[j]);
      const free = [0, 1, 2, 3].filter((c) => used.indexOf(c) === -1);
      cloudColor.push(free[Math.floor(rand() * free.length)]);
      cloud.push(P.length / STRIDE);
      point(pos[i], C.CLOUD + cloudColor[i], G.CLOUD, 0.85, 3.6, 0);
    }
  })();

  const Pf = new Float32Array(P);
  const Lf = new Float32Array(L);
  const nP = Pf.length / STRIDE;
  const nL = Lf.length / STRIDE;

  function mean(list) {
    const c = [0, 0, 0];
    list.forEach((p) => {
      c[0] += p[0] / list.length;
      c[1] += p[1] / list.length;
      c[2] += p[2] / list.length;
    });
    return c;
  }

  const basins = mean(minima.map((m) => ground(m[0], m[1])));

  /* Viewpoints ---------------------------------------------------------
     t: look-at target, d: distance, yaw/pitch in radians, shift: where the
     target sits horizontally (-1 left margin … 1 right margin, wide screens
     only). */

  const VIEWS = {
    // Low over the chart, looking across the basins to the far rim.
    hero: { t: [90, -70, 60], d: 1120, yaw: 0.62, pitch: 0.27, shift: 0.45 },
    // Straight down onto the basins: a contour plot with the descents on it.
    research: { t: basins, d: 1080, yaw: 1.2, pitch: 1.08, shift: 1.05 },
    // Across to the western rise.
    publications: { t: ground(-1.15, 0.75), d: 860, yaw: -0.4, pitch: 0.42, shift: -0.7 },
    // A slow pan around the eastern hill.
    experienceA: { t: ground(1.2, 0.9), d: 800, yaw: 0.95, pitch: 0.34, shift: 0.9 },
    experienceB: { t: ground(1.2, 0.9), d: 780, yaw: 1.4, pitch: 0.3, shift: 0.9 },
    // Orbit the middle of the chart.
    projectsA: { t: [0, -90, 0], d: 1180, yaw: 2.3, pitch: 0.36, shift: 0.9 },
    projectsB: { t: [0, -90, 0], d: 1180, yaw: 3.8, pitch: 0.32, shift: 0.9 },
    // Pull back above everything.
    contact: { t: [0, -60, 0], d: 2500, yaw: 4.4, pitch: 1.1, shift: 0.4 },
  };

  const newView = () => ({ t: [0, 0, 0], d: 0, yaw: 0, pitch: 0, shift: 0 });

  function copyView(src, out) {
    out.t[0] = src.t[0];
    out.t[1] = src.t[1];
    out.t[2] = src.t[2];
    out.d = src.d;
    out.yaw = src.yaw;
    out.pitch = src.pitch;
    out.shift = src.shift;
    return out;
  }

  function blendView(a, b, t, out) {
    out.t[0] = lerp(a.t[0], b.t[0], t);
    out.t[1] = lerp(a.t[1], b.t[1], t);
    out.t[2] = lerp(a.t[2], b.t[2], t);
    // Distance blends in log space so zooms feel even.
    out.d = Math.exp(lerp(Math.log(a.d), Math.log(b.d), t));
    out.yaw = lerp(a.yaw, b.yaw, t);
    out.pitch = lerp(a.pitch, b.pitch, t);
    out.shift = lerp(a.shift, b.shift, t);
    return out;
  }

  /* Scroll → viewpoint ------------------------------------------------- */

  let keys = [];
  let vh = window.innerHeight;

  function measure() {
    vh = window.innerHeight;
    const y = window.scrollY;
    const max = Math.max(1, root.scrollHeight - vh);
    const box = (id) => {
      const el = document.getElementById(id);
      if (!el) return null;
      const r = el.getBoundingClientRect();
      return { top: r.top + y, h: r.height };
    };
    // Each section holds its viewpoint (or pans A → B) while it fills the
    // viewport; the camera only travels while a section boundary crosses
    // the middle of the screen (a band 0.3 viewport tall).
    const plan = [
      ["hero", VIEWS.hero],
      ["research", VIEWS.research],
      ["publications", VIEWS.publications],
      ["experience", VIEWS.experienceA, VIEWS.experienceB],
      ["projects", VIEWS.projectsA, VIEWS.projectsB],
    ];
    const k = [];
    plan.forEach((step, i) => {
      const b = i === 0 ? { top: 0, h: (box("research") || { top: vh }).top } : box(step[0]);
      if (!b) return;
      let sIn = i === 0 ? 0 : b.top - vh * 0.35;
      // Short sections keep their view until their top nears the header.
      let sOut = Math.max(b.top + b.h - vh * 0.65, b.top - vh * 0.05);
      // The last section orbits until the footer arrives; the pull-back
      // takes only the final stretch of scroll.
      if (i === plan.length - 1) sOut = Math.max(sOut, max - vh * 0.12);
      if (sOut < sIn) sIn = sOut = (sIn + sOut) / 2;
      k.push({ s: sIn, v: step[1], sv: step[1] });
      k.push({ s: sOut, v: step[2] || step[1], sv: step[1], pan: !!step[2] });
    });
    k.push({ s: max, v: VIEWS.contact, sv: VIEWS.contact });
    for (let i = 1; i < k.length; i += 1) {
      k[i].s = clamp(Math.max(k[i].s, k[i - 1].s), 0, max);
    }
    keys = k;
  }

  function segment(s) {
    for (let i = 0; i < keys.length - 1; i += 1) {
      if (s < keys[i + 1].s) {
        const a = keys[i];
        const b = keys[i + 1];
        return { a, b, t: b.s > a.s ? clamp((s - a.s) / (b.s - a.s), 0, 1) : 1 };
      }
    }
    return null;
  }

  function viewAt(s, out) {
    if (s <= keys[0].s) return copyView(keys[0].v, out);
    const g = segment(s);
    if (!g) return copyView(keys[keys.length - 1].v, out);
    const t = g.b.pan ? g.t : easeInOut(g.t);
    return blendView(g.a.v, g.b.v, t, out);
  }

  // Reduced motion / static fallback: one viewpoint per section.
  function staticView(s) {
    if (s <= keys[0].s) return keys[0].sv;
    const g = segment(s);
    if (!g) return keys[keys.length - 1].sv;
    return g.t < 0.5 || g.b.pan ? g.a.sv : g.b.sv;
  }

  /* Palette ------------------------------------------------------------
     One ink for the chart, one warm accent for whatever moves on it, and
     four muted tones for the constellation. pal: route, climb, edge, then
     the four graph colours. */

  const THEMES = {
    dark: {
      ink: [0.6, 0.73, 0.87],
      accent: [0.98, 0.74, 0.44],
      pal: [
        [0.98, 0.74, 0.44], [0.52, 0.85, 0.78], [0.56, 0.64, 0.76],
        [0.66, 0.8, 0.96], [0.52, 0.85, 0.78], [0.96, 0.8, 0.5], [0.95, 0.63, 0.56],
      ],
      alpha: 0.42,
      marks: 1,
      scrim: 0.3,
    },
    light: {
      ink: [0.09, 0.23, 0.41],
      accent: [0.76, 0.27, 0.14],
      pal: [
        [0.76, 0.27, 0.14], [0.08, 0.45, 0.42], [0.3, 0.38, 0.5],
        [0.12, 0.3, 0.52], [0.08, 0.45, 0.42], [0.74, 0.52, 0.14], [0.72, 0.32, 0.26],
      ],
      alpha: 0.4,
      marks: 1,
      scrim: 0.32,
    },
  };
  let theme = THEMES.light;
  let palFlat = new Float32Array(COLORS * 3);

  function isDark() {
    const attr = root.getAttribute("data-theme");
    if (attr === "dark") return true;
    if (attr === "light") return false;
    return darkMQ.matches;
  }

  function syncTheme() {
    theme = isDark() ? THEMES.dark : THEMES.light;
    palFlat = new Float32Array([].concat.apply([], theme.pal));
    kick();
  }

  /* Shaders ------------------------------------------------------------ */

  // The slow swell that makes the surface, and everything resting on it,
  // breathe.
  const GLSL_SWELL = [
    "float swell(vec2 p, float t) {",
    "  return 9.0 * sin(0.0021 * p.x + 0.0013 * p.y + 0.11 * t)",
    "       + 7.0 * sin(-0.0012 * p.x + 0.0026 * p.y - 0.083 * t + 1.7)",
    "       + 5.0 * sin(0.0034 * p.x - 0.0031 * p.y + 0.06 * t + 4.1);",
    "}",
  ].join("\n");

  // Shared by every vertex shader: the camera.
  const VS_COMMON = [
    "precision highp float;",
    "invariant gl_Position;",
    "uniform vec3 u_eye; uniform vec3 u_r; uniform vec3 u_u; uniform vec3 u_f;",
    "uniform vec2 u_res; uniform float u_cx; uniform float u_focal; uniform float u_d; uniform float u_time;",
    "uniform vec2 u_off;",
    GLSL_SWELL,
    "vec4 project(vec3 pos) {",
    "  vec3 d = pos - u_eye;",
    "  float z = dot(d, u_f);",
    "  const float n = 30.0; const float f = 9000.0;",
    "  return vec4((u_cx + u_off.x) * z + dot(d, u_r) * u_focal * 2.0 / u_res.x, u_off.y * z + dot(d, u_u) * u_focal * 2.0 / u_res.y,",
    "              z * (f + n) / (f - n) - 2.0 * f * n / (f - n), z);",
    "}",
    "float fog(float z) {",
    "  float zr = z / u_d;",
    "  return smoothstep(0.03, 0.22, zr) * (1.0 - smoothstep(1.05, 3.1, zr));",
    "}",
  ].join("\n");

  const VS_TERRAIN = [
    VS_COMMON,
    "attribute vec3 a_t;",
    "uniform vec4 u_spot; uniform float u_radius;",
    "varying vec2 v_xz; varying float v_fade; varying float v_edge; varying float v_spot;",
    "void main() {",
    "  float h = a_t.z + swell(a_t.xy, u_time);",
    "  gl_Position = project(vec3(a_t.x, h, a_t.y));",
    "  v_edge = 1.0 - smoothstep(0.55, 0.97, length(a_t.xy) / u_radius);",
    "  v_fade = fog(gl_Position.w) * v_edge;",
    "  v_xz = a_t.xy;",
    "  v_spot = u_spot.w * (1.0 - smoothstep(0.3, 1.0, length(a_t.xy - u_spot.xy) / u_spot.z));",
    "}",
  ].join("\n");

  const FS_HEAD = [
    "#extension GL_OES_standard_derivatives : enable",
    "#ifdef GL_FRAGMENT_PRECISION_HIGH",
    "precision highp float;",
    "#else",
    "precision mediump float;",
    "#endif",
  ].join("\n");

  // Depth only: the surface hides whatever lies behind its ridges.
  const FS_DEPTH = [
    FS_HEAD,
    "varying float v_edge;",
    "void main() { if (v_edge < 0.02) discard; gl_FragColor = vec4(0.0); }",
  ].join("\n");

  // Contour lines from the height under each pixel. Line width is held constant
  // in pixels; where levels crowd together the fine lines fade out and only
  // every fifth remains, the way a map generalises at small scale.
  const FS_CONTOUR = [
    FS_HEAD,
    "varying vec2 v_xz; varying float v_fade; varying float v_edge; varying float v_spot;",
    "uniform float c_time; uniform float c_scale; uniform float c_relief;",
    GLSL_SWELL,
    GLSL_LOSS,
    "uniform float c_step; uniform float c_lw; uniform float c_scrim; uniform float c_col; uniform float c_dpr;",
    "uniform float c_focus; uniform float c_alpha; uniform float c_fade;",
    "uniform vec3 c_ink; uniform vec3 c_accent; uniform vec2 c_view; uniform vec3 c_ptr;",
    "void main() {",
    "  float c = (c_relief * loss(v_xz / c_scale) + swell(v_xz, c_time)) / c_step;",
    "  float w = fwidth(c) + 1e-5;",
    "  float d1 = abs(fract(c - 0.5) - 0.5) / w;",
    "  float fine = (1.0 - smoothstep(c_lw * 0.5 - 0.3, c_lw * 0.5 + 0.7, d1)) * (1.0 - smoothstep(0.16, 0.42, w));",
    "  float d5 = abs(fract(c / 5.0 - 0.5) - 0.5) * 5.0 / w;",
    "  float bold = (1.0 - smoothstep(c_lw * 0.8 - 0.3, c_lw * 0.8 + 0.7, d5)) * (1.0 - smoothstep(0.8, 2.1, w));",
    "  float a = max(fine * 0.5, bold);",
    "  vec2 px = gl_FragCoord.xy / c_dpr;",
    // Scrim: everything dims behind the text column.
    "  float sc = mix(c_scrim, 1.0, smoothstep(c_col - 40.0, c_col + 90.0, abs(px.x - c_view.x * 0.5)));",
    "  float prox = max(0.0, 1.0 - distance(px, c_ptr.xy) / 220.0);",
    "  a *= v_fade * sc * c_alpha * c_fade;",
    "  a *= 1.0 + 0.9 * prox * prox * c_ptr.z;",
    "  a *= 1.0 + c_focus * (1.5 * v_spot - 0.4 * (1.0 - v_spot));",
    "  a = clamp(a, 0.0, 1.0);",
    "  vec3 col = mix(c_ink, c_accent, 0.7 * v_spot * c_focus);",
    "  gl_FragColor = vec4(col * a, a);",
    "}",
  ].join("\n");

  const VS_MARKS = [
    VS_COMMON,
    "attribute vec3 a_pos; attribute float a_ci; attribute vec4 a_p; attribute vec3 a_q;",
    "uniform float u_scrimMin; uniform float u_col; uniform float u_dpr; uniform float u_alpha;",
    "uniform float u_focusOn; uniform float u_fade;",
    "uniform float u_focus[" + GROUPS + "];",
    "uniform vec3 u_pal[" + COLORS + "];",
    "varying vec4 v_col; varying float v_halo;",
    "void main() {",
    "  vec3 pos = a_pos;",
    "  float w = a_p.x; float ph = a_p.y; float g = a_p.z; float a = a_p.w;",
    "  float t = u_time;",
    "  vec3 col = u_pal[0];",
    "  for (int k = 0; k < " + COLORS + "; k++) { if (float(k) == a_ci) col = u_pal[k]; }",
    "  float grow = 0.0;",
    "  v_halo = 0.0;",
    "  if (g < 1.5) {",
    // Routes rest on the surface. Behind the optimiser the dashes fill in
    // and fade; it eases into the basin and the route goes quiet again.
    "    pos.y += swell(pos.xz, t);",
    "    if (w >= 0.0) {",
    "      float life = fract(t * a_q.x + a_q.y);",
    "      float head = 1.0 - (1.0 - life) * (1.0 - life);",
    "      float vis = smoothstep(0.0, 0.06, life) * (1.0 - smoothstep(0.82, 1.0, life));",
    "      float dd = head - w;",
    "      a = a * 0.62 + (dd >= 0.0 ? exp(-dd * 4.5) : 0.0) * vis * 0.95;",
    "    } else if (w < -1.5) {",
    "      v_halo = 1.0;",
    "    }",
    "  } else if (g < 2.5) {",
    // Constellation points breathe a little, and flash when recoloured.
    "    a *= 0.78 + 0.22 * sin(t * (0.35 + fract(ph * 7.31) * 0.6) + ph * 6.2832);",
    "    a += w * 1.2; grow += w * 1.3;",
    "  }",
    "  float f = 0.0;",
    "  for (int k = 0; k < " + GROUPS + "; k++) { if (float(k) == floor(g + 0.5)) f = u_focus[k]; }",
    "  float fm = 1.0 + u_focusOn * (1.3 * f - 0.5 * (1.0 - f));",
    "  gl_Position = project(pos);",
    "  float z = gl_Position.w;",
    "  float px = (gl_Position.x / max(z, 1.0) * 0.5 + 0.5) * u_res.x;",
    "  float sc = mix(u_scrimMin, 1.0, smoothstep(u_col - 40.0, u_col + 90.0, abs(px - u_res.x * 0.5)));",
    "  a *= fog(z) * fm * sc * u_alpha * u_fade;",
    "  v_col = vec4(col, clamp(a, 0.0, 1.0));",
    "#ifdef POINTS",
    "  float size = clamp(a_q.z * u_focal / max(z, 30.0), 2.2, 5.0) * (1.0 + grow) * (1.0 + 0.3 * f * u_focusOn);",
    "  gl_PointSize = size * (1.0 + 2.4 * v_halo) * u_dpr;",
    "#endif",
    "}",
  ].join("\n");

  // A crisp dot; the travelling optimisers get a soft halo around theirs.
  const FS_POINTS = [
    "precision mediump float;",
    "varying vec4 v_col; varying float v_halo;",
    "void main() {",
    "  float r = length(gl_PointCoord - 0.5) * 2.0;",
    "  if (r > 1.0) discard;",
    "  float disc = 1.0 - smoothstep(0.7, 1.0, r);",
    "  float core = 1.0 - smoothstep(0.2, 0.3, r);",
    "  float halo = core + (1.0 - r) * (1.0 - r) * 0.34;",
    "  float a = v_col.a * mix(disc, min(halo, 1.0), v_halo);",
    "  gl_FragColor = vec4(v_col.rgb * a, a);",
    "}",
  ].join("\n");

  const FS_LINES = [
    "precision mediump float;",
    "varying vec4 v_col; varying float v_halo;",
    "void main() { gl_FragColor = vec4(v_col.rgb * v_col.a, v_col.a); }",
  ].join("\n");

  let progDepth = null;
  let progContour = null;
  let progP = null;
  let progL = null;
  let bufT = null;
  let bufTI = null;
  let bufP = null;
  let bufL = null;

  function compile(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }

  function program(vs, fs, attribs) {
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
    attribs.forEach((n, i) => gl.bindAttribLocation(p, i, n));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {};
    const count = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < count; i += 1) {
      const name = gl.getActiveUniform(p, i).name;
      u[name.replace("[0]", "")] = gl.getUniformLocation(p, name);
    }
    return { p, u };
  }

  function setupGL() {
    const marks = ["a_pos", "a_ci", "a_p", "a_q"];
    progDepth = program(VS_TERRAIN, FS_DEPTH, ["a_t"]);
    progContour = program(VS_TERRAIN, FS_CONTOUR, ["a_t"]);
    progP = program("#define POINTS\n" + VS_MARKS, FS_POINTS, marks);
    progL = program(VS_MARKS, FS_LINES, marks);
    bufT = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, bufT);
    gl.bufferData(gl.ARRAY_BUFFER, terrainV, gl.STATIC_DRAW);
    bufTI = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bufTI);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, terrainI, gl.STATIC_DRAW);
    bufP = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, bufP);
    gl.bufferData(gl.ARRAY_BUFFER, Pf, gl.DYNAMIC_DRAW);
    bufL = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, bufL);
    gl.bufferData(gl.ARRAY_BUFFER, Lf, gl.STATIC_DRAW);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    // The depth pass sits a hair behind the lines drawn over it.
    gl.polygonOffset(1.5, 2);
    gl.clearColor(0, 0, 0, 0);
  }

  function bindTerrain() {
    gl.bindBuffer(gl.ARRAY_BUFFER, bufT);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bufTI);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
    gl.disableVertexAttribArray(1);
    gl.disableVertexAttribArray(2);
    gl.disableVertexAttribArray(3);
  }

  function bindMarks(buf) {
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    const b = STRIDE * 4;
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, b, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 1, gl.FLOAT, false, b, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.FLOAT, false, b, 16);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 3, gl.FLOAT, false, b, 32);
  }

  /* State -------------------------------------------------------------- */

  let W = 0;
  let H = 0;
  let dpr = 1;
  let dprCap = compact ? 1.25 : 1.5;
  let focal = 1;
  let shiftMax = 0;
  let lost = false;

  let staticMode = reduceMQ.matches;
  let quality = 0; // 0 full, 1 reduced; static mode is the last step.

  const cam = newView();
  const goal = newView();
  const view = newView();
  const fromView = newView();
  let shown = null;
  let fadeT = 1;

  const ptr = { x: 0, y: 0, tx: 0, ty: 0, s: 0, on: false, moved: 0 };
  const focus = {
    groups: new Float32Array(GROUPS),
    spot: new Float32Array([0, 0, 1, 0]),
    amt: 0,
    target: 0,
    c: [0, 0, 0],
  };

  let recolorOrder = null;
  let recolorAt = 0;
  let recolorAcc = 0;
  let recolorSteps = 0;
  const flashing = new Set();

  let time = 0;
  let raf = 0;
  let last = 0;
  let lastDraw = 0;
  let started = false;

  /* Sizing ------------------------------------------------------------- */

  function resize() {
    const rect = canvas.getBoundingClientRect();
    W = Math.max(1, rect.width);
    H = Math.max(1, rect.height);
    dpr = Math.min(window.devicePixelRatio || 1, dprCap);
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    if (!lost) gl.viewport(0, 0, canvas.width, canvas.height);
    focal = Math.max(W, H) * 0.78;
    shiftMax = smooth(980, 1280, W) * Math.min(W * 0.3, (W - 760) / 2 + 120);
    measure();
    kick();
  }

  /* Drawing ------------------------------------------------------------ */

  function camera(prog, v, t) {
    const u = prog.u;
    const cp = Math.cos(v.pitch);
    const sp = Math.sin(v.pitch);
    const cy = Math.cos(v.yaw);
    const sy = Math.sin(v.yaw);
    gl.uniform3f(u.u_eye, v.t[0] + v.d * cp * sy, v.t[1] + v.d * sp, v.t[2] + v.d * cp * cy);
    gl.uniform3f(u.u_f, -cp * sy, -sp, -cp * cy);
    gl.uniform3f(u.u_r, cy, 0, -sy);
    gl.uniform3f(u.u_u, -sy * sp, cp, -cy * sp);
    gl.uniform2f(u.u_res, W, H);
    gl.uniform1f(u.u_cx, (v.shift * shiftMax * 2) / W);
    gl.uniform1f(u.u_focal, focal);
    gl.uniform1f(u.u_d, v.d);
    gl.uniform1f(u.u_time, t);
    gl.uniform2f(u.u_off, 0, 0);
  }

  function draw(v, fade) {
    const moving = !staticMode;
    const t = moving ? time : 9.5;
    const scrim = compact ? theme.scrim * 0.8 : theme.scrim;
    const col = Math.min(W, 760) / 2;

    // 1. Depth only, so near ridges hide the lines behind them.
    gl.depthMask(true);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.colorMask(false, false, false, false);
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.useProgram(progDepth.p);
    camera(progDepth, v, t);
    gl.uniform1f(progDepth.u.u_radius, RADIUS);
    gl.uniform4fv(progDepth.u.u_spot, focus.spot);
    bindTerrain();
    gl.drawElements(gl.TRIANGLES, terrainI.length, gl.UNSIGNED_SHORT, 0);
    gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.colorMask(true, true, true, true);
    gl.depthMask(false);

    // 2. Contours.
    let u = progContour.u;
    gl.useProgram(progContour.p);
    camera(progContour, v, t);
    gl.uniform1f(u.u_radius, RADIUS);
    gl.uniform4fv(u.u_spot, focus.spot);
    gl.uniform1f(u.c_time, t);
    gl.uniform1f(u.c_scale, S);
    gl.uniform1f(u.c_relief, RELIEF);
    gl.uniform1f(u.c_step, STEP);
    gl.uniform1f(u.c_lw, Math.max(1, dpr * 0.85));
    gl.uniform1f(u.c_scrim, scrim);
    gl.uniform1f(u.c_col, col);
    gl.uniform1f(u.c_dpr, dpr);
    gl.uniform1f(u.c_focus, focus.amt);
    gl.uniform1f(u.c_alpha, theme.alpha);
    gl.uniform1f(u.c_fade, fade);
    gl.uniform3fv(u.c_ink, theme.ink);
    gl.uniform3fv(u.c_accent, theme.accent);
    gl.uniform2f(u.c_view, W, H);
    gl.uniform3f(u.c_ptr, ptr.x, H - ptr.y, moving ? ptr.s : 0);
    gl.drawElements(gl.TRIANGLES, terrainI.length, gl.UNSIGNED_SHORT, 0);

    // 3. Routes, rings and constellation edges, then the points.
    [progL, progP].forEach((prog) => {
      u = prog.u;
      gl.useProgram(prog.p);
      camera(prog, v, t);
      gl.uniform1f(u.u_scrimMin, scrim);
      gl.uniform1f(u.u_col, col);
      gl.uniform1f(u.u_dpr, dpr);
      gl.uniform1f(u.u_alpha, theme.marks);
      gl.uniform1f(u.u_focusOn, focus.amt);
      gl.uniform1fv(u.u_focus, focus.groups);
      gl.uniform1f(u.u_fade, fade);
      gl.uniform3fv(u.u_pal, palFlat);
      if (prog === progL) {
        // GL lines are one device pixel wide; on dense screens draw them
        // again a pixel over so they keep the weight of a hairline.
        bindMarks(bufL);
        gl.drawArrays(gl.LINES, 0, nL);
        if (dpr >= 1.5) {
          gl.uniform2f(u.u_off, 2 / (W * dpr), 0);
          gl.drawArrays(gl.LINES, 0, nL);
          gl.uniform2f(u.u_off, 0, 2 / (H * dpr));
          gl.drawArrays(gl.LINES, 0, nL);
        }
      } else {
        bindMarks(bufP);
        gl.drawArrays(gl.POINTS, 0, nP);
      }
    });
  }

  /* Simulation --------------------------------------------------------- */

  // Each optimiser is a single point moved along its route. The shader
  // lights the route behind it with the same easing.
  function stepRunners(t) {
    runners.forEach((r) => {
      const life = fract(t * r.rate + r.off);
      const head = 1 - (1 - life) * (1 - life);
      const f = head * (r.pts.length - 1);
      const k = Math.min(r.pts.length - 2, Math.floor(f));
      const a = r.pts[k];
      const b = r.pts[k + 1];
      const base = r.i * STRIDE;
      Pf[base] = lerp(a[0], b[0], f - k);
      Pf[base + 1] = lerp(a[1], b[1], f - k);
      Pf[base + 2] = lerp(a[2], b[2], f - k);
      Pf[base + 7] = smooth(0, 0.06, life) * (1 - smooth(0.82, 1, life));
    });
  }

  function upload() {
    if (lost) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, bufP);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, Pf);
  }

  function startRecolor() {
    const order = [0];
    const seen = new Uint8Array(cloud.length);
    seen[0] = 1;
    for (let i = 0; i < order.length; i += 1) {
      cloudAdj[order[i]].forEach((j) => {
        if (!seen[j]) {
          seen[j] = 1;
          order.push(j);
        }
      });
    }
    for (let i = 0; i < cloud.length; i += 1) if (!seen[i]) order.push(i);
    recolorOrder = order;
    recolorAt = 0;
    recolorAcc = 0;
    recolorSteps = 0;
    announce("Recoloring the graph above the chart, one vertex at a time.");
    kick();
  }

  function stepRecolor(dt) {
    if (recolorOrder) {
      recolorAcc += dt;
      const every = 4.2 / recolorOrder.length;
      while (recolorAcc >= every && recolorOrder) {
        recolorAcc -= every;
        const v = recolorOrder[recolorAt];
        const used = cloudAdj[v].map((j) => cloudColor[j]);
        const free = [0, 1, 2, 3].filter((c) => c !== cloudColor[v] && used.indexOf(c) === -1);
        if (free.length) {
          cloudColor[v] = free[Math.floor(rand() * free.length)];
          const base = cloud[v] * STRIDE;
          Pf[base + 3] = C.CLOUD + cloudColor[v];
          if (!staticMode) {
            Pf[base + 4] = 1;
            flashing.add(v);
          }
          recolorSteps += 1;
        }
        recolorAt += 1;
        if (recolorAt >= recolorOrder.length) {
          recolorOrder = null;
          announce(recolorSteps + " single-vertex recolorings, and the coloring stayed proper after every one.");
        }
      }
    }
    flashing.forEach((v) => {
      const i = cloud[v] * STRIDE + 4;
      Pf[i] = Math.max(0, Pf[i] - dt * 1.6);
      if (Pf[i] === 0) flashing.delete(v);
    });
  }

  /* Frame loop --------------------------------------------------------- */

  const perf = { frames: 0, slow: 0, warm: 0 };

  function degrade() {
    quality += 1;
    if (quality === 1) {
      dprCap = 1;
      resize();
    } else {
      setStatic(true);
    }
  }

  // GPU work is asynchronous, so watch frame spacing rather than JS cost.
  function watchPerf(dt) {
    if (staticMode || document.hidden) return;
    perf.warm += dt;
    if (perf.warm < 1.5 || dt > 0.25) return;
    perf.frames += 1;
    if (dt > 0.026) perf.slow += 1;
    if (perf.frames < 90) return;
    if (perf.slow / perf.frames > 0.35) degrade();
    perf.frames = perf.slow = 0;
  }

  function frame(now) {
    raf = 0;
    if (lost || !W) return;
    const dt = Math.min(0.1, last ? (now - last) / 1000 : 0.016);
    last = now;

    if (staticMode) {
      const want = staticView(window.scrollY);
      if (!shown) {
        shown = want;
        fadeT = 1;
      } else if (want !== shown) {
        copyView(shown, fromView);
        shown = want;
        fadeT = 0;
      }
      focus.amt = focus.target;
      stepRecolor(dt);
      stepRunners(9.5);
      upload();
      fadeT = Math.min(1, fadeT + dt / 0.7);
      gl.clear(gl.COLOR_BUFFER_BIT);
      if (fadeT < 1) {
        const t = easeInOut(fadeT);
        draw(fromView, 1 - t);
        draw(shown, t);
        raf = requestAnimationFrame(frame);
      } else {
        draw(shown, 1);
        if (recolorOrder) raf = requestAnimationFrame(frame);
      }
      reveal();
      return;
    }

    // Camera: damped toward the scroll-driven goal.
    viewAt(window.scrollY, goal);
    blendView(cam, goal, 1 - Math.exp(-dt * 3.6), cam);

    const kp = 1 - Math.exp(-dt * 6);
    ptr.x = lerp(ptr.x, ptr.tx, kp);
    ptr.y = lerp(ptr.y, ptr.ty, kp);
    ptr.s = lerp(ptr.s, ptr.on && fineMQ.matches ? 1 : 0, 1 - Math.exp(-dt * 3));
    focus.amt = lerp(focus.amt, focus.target, 1 - Math.exp(-dt * 5));
    if (!focus.target && focus.amt < 0.002) focus.amt = 0;

    copyView(cam, view);
    if (ptr.s > 0.001) {
      view.yaw += (ptr.x / W - 0.5) * 0.06 * ptr.s;
      view.pitch += (ptr.y / H - 0.5) * 0.035 * ptr.s;
    }
    if (focus.amt > 0.001) {
      const pull = 0.16 * focus.amt;
      view.t[0] = lerp(view.t[0], focus.c[0], pull);
      view.t[1] = lerp(view.t[1], focus.c[1], pull);
      view.t[2] = lerp(view.t[2], focus.c[2], pull);
    }

    time += dt;
    stepRecolor(dt);

    // Once the camera has settled and nothing is happening, ambient motion
    // runs at half rate to save battery.
    const settled =
      Math.abs(cam.t[0] - goal.t[0]) + Math.abs(cam.t[1] - goal.t[1]) + Math.abs(cam.t[2] - goal.t[2]) < 0.6 &&
      Math.abs(cam.d - goal.d) < 0.6 &&
      Math.abs(cam.yaw - goal.yaw) < 0.0015 &&
      Math.abs(focus.amt - focus.target) < 0.01 &&
      now - ptr.moved > 1200 &&
      !recolorOrder &&
      !flashing.size;
    if (!settled || now - lastDraw > 31) {
      stepRunners(time);
      upload();
      gl.clear(gl.COLOR_BUFFER_BIT);
      draw(view, 1);
      lastDraw = now;
      if (!settled) watchPerf(dt);
      reveal();
    }

    raf = requestAnimationFrame(frame);
  }

  function reveal() {
    if (started) return;
    started = true;
    canvas.classList.add("is-ready");
  }

  function kick() {
    if (!raf && !document.hidden && !lost) {
      last = 0;
      raf = requestAnimationFrame(frame);
    }
  }

  function setStatic(on) {
    staticMode = on;
    shown = null;
    if (!on) viewAt(window.scrollY, cam);
    perf.frames = perf.slow = perf.warm = 0;
    kick();
  }

  /* Foreground ↔ background links ---------------------------------------
     Hover (mouse), keyboard focus or tap (touch) on anything with a
     data-graph attribute picks out its place on the chart: the contours
     there warm to the accent colour and the camera leans toward it.
     spot: [u, v, radius]; groups: marks that brighten with it. */

  const WEST = [-1.15, 0.75, 0.75];
  const EAST = [1.2, 0.9, 0.8];
  const SOUTH = [1.0, -1.15, 0.7];
  const BASINS = [basins[0] / S, basins[2] / S, 0.95];
  const SKY = [G.CLOUD, G.CLOUD_EDGE];

  const KEYS = {
    llm: { spot: [0, 0, 1.7] },
    agents: { spot: EAST },
    rl: { spot: BASINS, groups: [G.DESCENT, G.ASCENT] },
    graph: { groups: SKY },
    moa: { spot: BASINS, groups: [G.DESCENT] },
    unlearn: { spot: [minima[0][0] + 0.1, minima[0][1], 0.5], groups: [G.ASCENT] },
    edit: { spot: WEST },
    anytime: { spot: EAST },
    bestlink: { spot: WEST },
    moike: { spot: WEST },
    akita: { spot: SOUTH },
    recolor: { groups: SKY },
  };

  const skyCentre = (function () {
    const pts = cloud.map((i) => [Pf[i * STRIDE], Pf[i * STRIDE + 1], Pf[i * STRIDE + 2]]);
    return mean(pts);
  })();

  let hoverEl = null;
  let focusEl = null;
  let tapEl = null;
  let tapY = 0;
  let shownEl = null;

  function setFocus(spec) {
    const found = (spec || "")
      .split(/\s+/)
      .map((k) => KEYS[k])
      .filter(Boolean);
    if (!found.length) {
      focus.target = 0;
    } else {
      focus.groups.fill(0);
      found.forEach((k) => (k.groups || []).forEach((g) => (focus.groups[g] = 1)));
      const spot = (found.filter((k) => k.spot)[0] || {}).spot;
      if (spot) {
        focus.spot.set([spot[0] * S, spot[1] * S, spot[2] * S, 1]);
        focus.c = ground(spot[0], spot[1]);
      } else {
        focus.spot[3] = 0;
        focus.c = skyCentre;
      }
      focus.target = 1;
    }
    kick();
  }

  function syncLinked() {
    // Keyboard focus wins over a resting mouse, which wins over a tap.
    const el = focusEl || hoverEl || tapEl;
    if (el === shownEl) return;
    if (shownEl) shownEl.classList.remove("is-linked");
    shownEl = el;
    if (el) el.classList.add("is-linked");
    setFocus(el ? el.getAttribute("data-graph") : "");
  }

  const linkedFrom = (node) => (node && node.closest ? node.closest("[data-graph]") : null);

  const keyboardFocus = (el) => {
    try {
      return el.matches(":focus-visible");
    } catch (err) {
      return true;
    }
  };

  document.addEventListener("pointerover", (e) => {
    if (e.pointerType !== "mouse") return;
    hoverEl = linkedFrom(e.target);
    syncLinked();
  });

  document.addEventListener("pointerout", (e) => {
    if (e.pointerType !== "mouse" || e.relatedTarget) return;
    hoverEl = null;
    syncLinked();
  });

  document.addEventListener("focusin", (e) => {
    focusEl = keyboardFocus(e.target) ? linkedFrom(e.target) : null;
    syncLinked();
  });

  document.addEventListener("focusout", (e) => {
    if (!e.relatedTarget) {
      focusEl = null;
      syncLinked();
    }
  });

  document.addEventListener("click", (e) => {
    if (fineMQ.matches) return;
    const el = linkedFrom(e.target);
    tapEl = el && el !== tapEl ? el : null;
    tapY = window.scrollY;
    syncLinked();
  });

  /* Pointer layer (desktop): contours near the cursor darken a little,
     and the camera leans a degree or two toward it. */

  window.addEventListener(
    "pointermove",
    (e) => {
      if (e.pointerType !== "mouse") return;
      ptr.tx = e.clientX;
      ptr.ty = e.clientY;
      if (!ptr.on) {
        ptr.x = ptr.tx;
        ptr.y = ptr.ty;
      }
      ptr.on = true;
      ptr.moved = performance.now();
    },
    { passive: true }
  );

  document.documentElement.addEventListener("pointerleave", () => {
    ptr.on = false;
    ptr.moved = performance.now();
  });

  /* Graph Theory tag: recolor the constellation ------------------------- */

  let note = null;
  let noteTimer = 0;

  function announce(text) {
    if (!note) {
      note = document.createElement("p");
      note.className = "scene-note";
      note.setAttribute("role", "status");
      document.body.appendChild(note);
    }
    note.textContent = text;
    note.classList.add("is-shown");
    window.clearTimeout(noteTimer);
    noteTimer = window.setTimeout(() => note.classList.remove("is-shown"), 5200);
  }

  /* Wiring ------------------------------------------------------------- */

  try {
    setupGL();
  } catch (e) {
    root.classList.remove("has-scene");
    return;
  }

  (function () {
    const li = document.querySelector('.tag[data-graph~="graph"]');
    if (!li) return;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "tag tag-btn";
    btn.setAttribute("data-graph", li.getAttribute("data-graph"));
    btn.title = "Recolor the background graph";
    btn.innerHTML = li.innerHTML + '<span class="sr-only">: recolor the background graph</span>';
    li.removeAttribute("data-graph");
    li.className = "tag-item";
    li.textContent = "";
    li.appendChild(btn);
    btn.addEventListener("click", startRecolor);
  })();

  let measureQueued = false;
  function queueMeasure() {
    if (measureQueued) return;
    measureQueued = true;
    requestAnimationFrame(() => {
      measureQueued = false;
      measure();
      kick();
    });
  }

  window.addEventListener(
    "scroll",
    () => {
      if (tapEl && Math.abs(window.scrollY - tapY) > vh * 0.6) {
        tapEl = null;
        syncLinked();
      }
      kick();
    },
    { passive: true }
  );

  window.addEventListener("resize", queueMeasure, { passive: true });

  if ("ResizeObserver" in window) {
    new ResizeObserver(resize).observe(canvas);
    new ResizeObserver(queueMeasure).observe(document.body);
  } else {
    window.addEventListener("resize", resize, { passive: true });
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      cancelAnimationFrame(raf);
      raf = 0;
    } else {
      kick();
    }
  });

  canvas.addEventListener("webglcontextlost", (e) => {
    e.preventDefault();
    lost = true;
    cancelAnimationFrame(raf);
    raf = 0;
  });

  canvas.addEventListener("webglcontextrestored", () => {
    lost = false;
    gl.getExtension("OES_standard_derivatives");
    setupGL();
    resize();
  });

  new MutationObserver(syncTheme).observe(root, { attributes: true, attributeFilter: ["data-theme"] });
  darkMQ.addEventListener("change", syncTheme);
  reduceMQ.addEventListener("change", () => setStatic(reduceMQ.matches || quality >= 2));

  syncTheme();
  resize();
  viewAt(window.scrollY, cam);
  if (!staticMode) cam.d *= 1.15; // a short settle on arrival
  kick();
})();
