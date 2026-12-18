/* Project cards: a small interactive stage beside each description.

   Every stage is built here from an empty <div class="project-stage">, and
   its card is only switched to the two-column layout once the stage exists,
   so without this script the cards are plain text.

   The three stages are illustrations of what each project is about, not
   results from it:
     recolor     a graph whose vertices can be recolored one at a time
     objectives  three objectives that pull against each other
     trace       components exchanging messages, each hop written to a log

   Left alone, each stage plays itself, so it reads as something live that
   can be picked up; see attract() below. */
(function () {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function svgEl(name, attrs, parent) {
    const node = document.createElementNS(NS, name);
    for (const key in attrs) node.setAttribute(key, attrs[key]);
    if (parent) parent.appendChild(node);
    return node;
  }

  function label(parent, x, y, text, attrs) {
    const node = svgEl("text", Object.assign({ x: x, y: y }, attrs || {}), parent);
    node.textContent = text;
    return node;
  }

  /* The frame every stage shares: a drawing, a line of help, one button. */
  function scaffold(root, name, hintText, buttonText) {
    const svg = svgEl("svg", {
      class: "stage-svg",
      viewBox: "0 0 300 150",
      role: "group",
      "aria-label": name,
    });
    const foot = document.createElement("div");
    foot.className = "stage-foot";
    const hint = document.createElement("p");
    hint.className = "stage-hint";
    hint.setAttribute("role", "status");
    hint.textContent = hintText;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "stage-btn";
    btn.textContent = buttonText;
    foot.appendChild(hint);
    foot.appendChild(btn);
    root.appendChild(svg);
    root.appendChild(foot);
    return { svg: svg, hint: hint, btn: btn };
  }

  function tween(ms, step, done) {
    if (reduced || ms <= 0) {
      step(1);
      done();
      return;
    }
    let start = null;
    function frame(now) {
      if (start === null) start = now;
      const k = Math.min(1, (now - start) / ms);
      step(k * k * (3 - 2 * k));
      if (k < 1) requestAnimationFrame(frame);
      else done();
    }
    requestAnimationFrame(frame);
  }

  /* Autoplay: an untouched stage keeps moving, so a reader can tell it is
     interactive. It stops the moment they reach for it (the mouse is over
     it, or they press or type in it) and picks up again a little after they
     let go. Nothing plays off screen, in a hidden tab, or when reduced
     motion is asked for. */
  function attract(root, play) {
    if (reduced || !("IntersectionObserver" in window)) return;
    let visible = false;
    let hover = false;
    let holdUntil = 0;
    let running = false;
    let timer = 0;

    function update() {
      window.clearTimeout(timer);
      const wait = holdUntil - performance.now();
      const on = visible && !hover && !document.hidden && wait <= 0;
      if (on !== running) {
        running = on;
        if (on) play.start();
        else play.stop();
      }
      if (!on && wait > 0) timer = window.setTimeout(update, wait + 20);
    }

    function hold(ms) {
      holdUntil = Math.max(holdUntil, performance.now() + ms);
      update();
    }

    root.addEventListener("pointerenter", (ev) => {
      if (ev.pointerType !== "mouse") return;
      hover = true;
      update();
    });
    root.addEventListener("pointerleave", (ev) => {
      if (ev.pointerType !== "mouse") return;
      hover = false;
      hold(1600);
    });
    root.addEventListener("pointerdown", () => hold(7000));
    root.addEventListener("keydown", () => hold(9000));
    document.addEventListener("visibilitychange", update);
    new IntersectionObserver(
      (entries) => {
        visible = entries[entries.length - 1].isIntersecting;
        update();
      },
      { threshold: 0.35 }
    ).observe(root);
  }

  /* Graph Recoloring ---------------------------------------------------
     Click a vertex and it takes the next color none of its neighbors has,
     so the coloring stays proper after every move. With four colors some
     vertices are stuck until a neighbor moves first. */
  function recolor(root) {
    const POS = [[52, 75], [104, 28], [104, 122], [150, 75], [196, 28], [196, 122], [248, 75]];
    const EDGES = [
      [0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [1, 4],
      [2, 5], [3, 4], [3, 5], [4, 5], [4, 6], [5, 6],
    ];
    const START = [0, 1, 2, 3, 2, 1, 0];
    const NAMES = "abcd";
    const HELP = "Click a vertex to recolor it. Neighbors must stay different.";

    const ui = scaffold(root, "A graph you can recolor one vertex at a time", HELP, "Reset");
    const color = START.slice();
    let moves = 0;

    const nbrs = POS.map(() => []);
    const lines = EDGES.map((e) => {
      nbrs[e[0]].push(e[1]);
      nbrs[e[1]].push(e[0]);
      return svgEl(
        "line",
        { class: "edge", x1: POS[e[0]][0], y1: POS[e[0]][1], x2: POS[e[1]][0], y2: POS[e[1]][1] },
        ui.svg
      );
    });

    const nodes = POS.map((p, i) => {
      const g = svgEl("g", { class: "vx", tabindex: "0", role: "button" }, ui.svg);
      svgEl("circle", { cx: p[0], cy: p[1], r: 12.5 }, g);
      label(g, p[0], p[1] + 3.7, "", { class: "vx-name", "text-anchor": "middle" });
      g.addEventListener("click", () => move(i, false));
      g.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          move(i, false);
        }
      });
      const near = (on) => () =>
        EDGES.forEach((e, k) => {
          if (e[0] === i || e[1] === i) lines[k].classList.toggle("is-near", on);
        });
      g.addEventListener("pointerenter", near(true));
      g.addEventListener("pointerleave", near(false));
      g.addEventListener("focus", near(true));
      g.addEventListener("blur", near(false));
      return g;
    });

    function paint(i) {
      const g = nodes[i];
      g.setAttribute("class", "vx k" + color[i]);
      g.lastChild.textContent = NAMES[color[i]];
      g.setAttribute("aria-label", "Vertex " + (i + 1) + ", color " + NAMES[color[i]]);
    }

    /* The next color no neighbor of i is using, or -1 if there is none. */
    function free(i) {
      const taken = nbrs[i].map((j) => color[j]);
      for (let step = 1; step < 4; step++) {
        const next = (color[i] + step) % 4;
        if (taken.indexOf(next) < 0) return next;
      }
      return -1;
    }

    function move(i, auto) {
      const next = free(i);
      if (next >= 0) {
        color[i] = next;
        paint(i);
        if (auto) return;
        moves += 1;
        ui.hint.textContent =
          moves + (moves === 1 ? " move" : " moves") + ", and the coloring is still proper.";
        return;
      }
      if (auto) return;
      nodes[i].classList.remove("is-stuck");
      void nodes[i].getBoundingClientRect();
      nodes[i].classList.add("is-stuck");
      ui.hint.textContent = "Stuck: its neighbors use every other color. Move one first.";
    }

    ui.btn.addEventListener("click", () => {
      START.forEach((c, i) => {
        color[i] = c;
        paint(i);
      });
      moves = 0;
      ui.hint.textContent = HELP;
    });

    POS.forEach((_, i) => paint(i));

    /* Autoplay: a ring marks a vertex, as a click would, and it recolors. */
    const ring = svgEl("circle", { class: "tap", r: 12.5 }, ui.svg);
    let last = -1;
    let autoTimer = 0;

    function autoStep() {
      const open = POS.map((_, i) => i).filter((i) => i !== last && free(i) >= 0);
      if (!open.length) {
        last = -1;
        autoTimer = window.setTimeout(autoStep, 1300);
        return;
      }
      const i = open[Math.floor(Math.random() * open.length)];
      last = i;
      ring.setAttribute("cx", POS[i][0]);
      ring.setAttribute("cy", POS[i][1]);
      ring.classList.remove("is-on");
      void ring.getBoundingClientRect();
      ring.classList.add("is-on");
      autoTimer = window.setTimeout(() => {
        move(i, true);
        autoTimer = window.setTimeout(autoStep, 1300);
      }, 280);
    }

    attract(root, {
      start: () => {
        autoTimer = window.setTimeout(autoStep, 700);
      },
      stop: () => window.clearTimeout(autoTimer),
    });
  }

  /* MO-IKE --------------------------------------------------------------
     The three objectives the retriever balances sit at the corners; the
     point can be dragged between them, and favoring one corner costs the
     other two. */
  function objectives(root) {
    const CORNERS = [[150, 30], [50, 116], [250, 116]];
    const NAMES = ["Reliability", "Generality", "Specificity"];
    const TEXT_AT = [[150, 16], [50, 136], [250, 136]];
    const HOME = [0.44, 0.3, 0.26];

    const ui = scaffold(
      root,
      "Three objectives in tension",
      "Drag the point: favoring one objective costs the others.",
      "Center"
    );
    const svg = ui.svg;

    svgEl(
      "path",
      { class: "tri", d: "M" + CORNERS.map((c) => c.join(" ")).join("L") + "Z" },
      svg
    );
    const pulls = CORNERS.map(() => svgEl("line", { class: "pull" }, svg));
    const dots = CORNERS.map((c) => svgEl("circle", { class: "obj", cx: c[0], cy: c[1] }, svg));
    const names = NAMES.map((n, i) =>
      label(svg, TEXT_AT[i][0], TEXT_AT[i][1], n, { class: "obj-name", "text-anchor": "middle" })
    );

    const knob = svgEl("g", { class: "knob is-idle", tabindex: "0", role: "img" }, svg);
    const halo = svgEl("circle", { class: "knob-halo", r: 11 }, knob);
    const core = svgEl("circle", { class: "knob-core", r: 6.5 }, knob);
    const grip = svgEl("circle", { class: "knob-grip", r: 17 }, knob);

    let weights = HOME.slice();

    function bary(x, y) {
      const A = CORNERS[0];
      const B = CORNERS[1];
      const C = CORNERS[2];
      const d = (B[1] - C[1]) * (A[0] - C[0]) + (C[0] - B[0]) * (A[1] - C[1]);
      let a = ((B[1] - C[1]) * (x - C[0]) + (C[0] - B[0]) * (y - C[1])) / d;
      let b = ((C[1] - A[1]) * (x - C[0]) + (A[0] - C[0]) * (y - C[1])) / d;
      let c = 1 - a - b;
      a = Math.max(a, 0);
      b = Math.max(b, 0);
      c = Math.max(c, 0);
      const sum = a + b + c || 1;
      return [a / sum, b / sum, c / sum];
    }

    function place(w) {
      weights = w;
      const x = w[0] * CORNERS[0][0] + w[1] * CORNERS[1][0] + w[2] * CORNERS[2][0];
      const y = w[0] * CORNERS[0][1] + w[1] * CORNERS[1][1] + w[2] * CORNERS[2][1];
      [halo, core, grip].forEach((c) => {
        c.setAttribute("cx", x.toFixed(2));
        c.setAttribute("cy", y.toFixed(2));
      });
      CORNERS.forEach((c, i) => {
        const line = pulls[i];
        line.setAttribute("x1", x.toFixed(2));
        line.setAttribute("y1", y.toFixed(2));
        line.setAttribute("x2", c[0]);
        line.setAttribute("y2", c[1]);
        line.style.strokeWidth = (0.6 + 3.8 * w[i]).toFixed(2);
        line.style.opacity = (0.22 + 0.78 * Math.min(1, w[i] * 1.6)).toFixed(2);
        dots[i].setAttribute("r", (2.6 + 5.4 * w[i]).toFixed(2));
        names[i].style.opacity = (0.5 + 0.5 * Math.min(1, w[i] * 2)).toFixed(2);
      });
      knob.setAttribute(
        "aria-label",
        "Balance point: " +
          NAMES.map((n, i) => n.toLowerCase() + " " + Math.round(w[i] * 100) + "%").join(", ") +
          ". Arrow keys move it."
      );
    }

    function fromEvent(ev) {
      const m = svg.getScreenCTM();
      if (!m) return null;
      const p = new DOMPoint(ev.clientX, ev.clientY).matrixTransform(m.inverse());
      return bary(p.x, p.y);
    }

    const touched = () => knob.classList.remove("is-idle");

    let dragging = false;
    svg.addEventListener("pointerdown", (ev) => {
      if (ev.button) return;
      const w = fromEvent(ev);
      if (!w) return;
      dragging = true;
      try {
        svg.setPointerCapture(ev.pointerId);
      } catch (e) {
        /* capture is a nicety */
      }
      touched();
      place(w);
    });
    svg.addEventListener("pointermove", (ev) => {
      if (!dragging) return;
      const w = fromEvent(ev);
      if (w) place(w);
    });
    const release = () => {
      dragging = false;
    };
    svg.addEventListener("pointerup", release);
    svg.addEventListener("pointercancel", release);

    knob.addEventListener("keydown", (ev) => {
      const step = { ArrowLeft: [-6, 0], ArrowRight: [6, 0], ArrowUp: [0, -6], ArrowDown: [0, 6] }[ev.key];
      if (!step) return;
      ev.preventDefault();
      touched();
      place(bary(Number(core.getAttribute("cx")) + step[0], Number(core.getAttribute("cy")) + step[1]));
    });

    ui.btn.addEventListener("click", () => {
      const from = weights.slice();
      const to = [1 / 3, 1 / 3, 1 / 3];
      touched();
      tween(320, (k) => place(from.map((v, i) => v + (to[i] - v) * k)), () => {});
    });

    place(HOME.slice());

    /* Autoplay: the point drifts round the triangle, leaning toward each
       objective in turn, easing in from wherever it was left. */
    let raf = 0;
    let prev = 0;
    let angle = 0.15;

    function orbit(now) {
      const dt = prev ? Math.min(0.05, (now - prev) / 1000) : 0;
      prev = now;
      angle += dt * ((2 * Math.PI) / 11);
      const k = Math.min(1, dt * 2.2);
      place(
        weights.map((v, i) => {
          const target = 1 / 3 + 0.25 * Math.cos(angle - (i * 2 * Math.PI) / 3);
          return v + (target - v) * k;
        })
      );
      raf = requestAnimationFrame(orbit);
    }

    attract(root, {
      start: () => {
        prev = 0;
        raf = requestAnimationFrame(orbit);
      },
      stop: () => cancelAnimationFrame(raf),
    });
  }

  /* Akita ---------------------------------------------------------------
     Three components pass a request along; every hop lands as a row in the
     recorded trace underneath. Every third request misses the cache and
     has to go on to memory. Left alone, it keeps sending requests. */
  function trace(root) {
    const PARTS = [
      { name: "Core", x: 22 },
      { name: "Cache", x: 117 },
      { name: "Memory", x: 212 },
    ];
    const W = 66;
    const TOP = 10;
    const H = 30;
    const MID = TOP + H / 2;
    const COLS = [22, 70, 130, 196];
    const ROW0 = 91;
    const ROW_H = 14;
    const KEEP = 4;

    const ui = scaffold(
      root,
      "Components exchanging messages, with each hop recorded",
      "Every hop between components is written to the trace.",
      "Send request"
    );
    const svg = ui.svg;

    PARTS.slice(0, -1).forEach((p, i) =>
      svgEl("line", { class: "wire", x1: p.x + W, y1: MID, x2: PARTS[i + 1].x, y2: MID }, svg)
    );
    const boxes = PARTS.map((p) => {
      const g = svgEl("g", { class: "part" }, svg);
      svgEl("rect", { x: p.x, y: TOP, width: W, height: H, rx: 5 }, g);
      label(g, p.x + W / 2, MID + 3.2, p.name, { "text-anchor": "middle" });
      return g;
    });
    const dot = svgEl("circle", { class: "msg", cy: MID, r: 3.6 }, svg);

    ["time", "from", "to", "message"].forEach((h, i) =>
      label(svg, COLS[i], 68, h, { class: "th" })
    );
    svgEl("line", { class: "rule", x1: 22, y1: 74, x2: 278, y2: 74 }, svg);
    const rows = svgEl("g", { class: "rows" }, svg);
    const empty = label(svg, 150, ROW0 + ROW_H, "No rows yet", { class: "empty", "text-anchor": "middle" });

    const log = [];
    let clock = 0;
    let sent = 0;
    let busy = false;
    let queued = false;
    let playing = false;
    let autoTimer = 0;

    function render(fresh) {
      empty.style.display = log.length ? "none" : "";
      while (rows.firstChild) rows.removeChild(rows.firstChild);
      log.slice(-KEEP).forEach((r, i, shown) => {
        const g = svgEl("g", { class: fresh && i === shown.length - 1 ? "row is-new" : "row" }, rows);
        const y = ROW0 + i * ROW_H;
        [String(r.t), PARTS[r.from].name, PARTS[r.to].name, r.msg].forEach((cell, c) =>
          label(g, COLS[c], y, cell, { class: "td" })
        );
      });
    }

    function flash(i) {
      const g = boxes[i];
      g.classList.remove("is-hit");
      void g.getBoundingClientRect();
      g.classList.add("is-hit");
    }

    function hop(steps, done) {
      if (!steps.length) {
        done();
        return;
      }
      const s = steps[0];
      const forward = s.from < s.to;
      const x0 = PARTS[s.from].x + (forward ? W : 0);
      const x1 = PARTS[s.to].x + (forward ? 0 : W);
      dot.classList.add("is-on");
      tween(
        460,
        (k) => dot.setAttribute("cx", (x0 + (x1 - x0) * k).toFixed(2)),
        () => {
          clock += s.cost;
          log.push({ t: clock, from: s.from, to: s.to, msg: s.msg });
          render(true);
          flash(s.to);
          hop(steps.slice(1), done);
        }
      );
    }

    function send(auto) {
      if (busy) {
        if (!auto) queued = true;
        return;
      }
      busy = true;
      window.clearTimeout(autoTimer);
      if (auto) {
        /* Show the button being "pressed" for the reader. */
        ui.btn.classList.add("is-auto");
        window.setTimeout(() => ui.btn.classList.remove("is-auto"), 520);
      }
      const miss = sent % 3 === 0;
      sent += 1;
      clock += 2;
      const steps = miss
        ? [
            { from: 0, to: 1, msg: "read request", cost: 1 },
            { from: 1, to: 2, msg: "read request", cost: 1 },
            { from: 2, to: 1, msg: "data ready", cost: 8 },
            { from: 1, to: 0, msg: "data ready", cost: 1 },
          ]
        : [
            { from: 0, to: 1, msg: "read request", cost: 1 },
            { from: 1, to: 0, msg: "data ready", cost: 2 },
          ];
      hop(steps, () => {
        dot.classList.remove("is-on");
        busy = false;
        if (log.length > 12) log.splice(0, log.length - 12);
        ui.hint.textContent = miss
          ? "Cache miss: four hops, four rows recorded."
          : "Cache hit: two hops, two rows recorded.";
        if (queued) {
          queued = false;
          send(false);
        } else if (playing) {
          autoTimer = window.setTimeout(() => send(true), 2400);
        }
      });
    }

    ui.btn.addEventListener("click", () => send(false));
    boxes[0].classList.add("is-source");
    boxes[0].addEventListener("click", () => send(false));
    render(false);

    /* With reduced motion nothing plays, so one request is recorded up
       front and the trace is not empty. */
    if (reduced || !("IntersectionObserver" in window)) send(false);

    attract(root, {
      start: () => {
        playing = true;
        if (!busy) autoTimer = window.setTimeout(() => send(true), 900);
      },
      stop: () => {
        playing = false;
        window.clearTimeout(autoTimer);
      },
    });
  }

  const DEMOS = { recolor: recolor, objectives: objectives, trace: trace };

  document.querySelectorAll(".project-stage[data-demo]").forEach((root) => {
    const build = DEMOS[root.getAttribute("data-demo")];
    if (!build) return;
    try {
      build(root);
    } catch (e) {
      root.textContent = "";
      return;
    }
    const card = root.closest(".project");
    if (card) card.classList.add("has-stage");
  });
})();
