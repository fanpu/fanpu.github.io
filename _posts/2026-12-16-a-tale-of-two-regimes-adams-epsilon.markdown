---
title: "A Tale of Two Regimes: Adam's ε"
layout: distill
tags: [machine-learning]
cover: mt_aspiring_1_valley_flats.webp
cover_preview: mt_aspiring_1_valley_flats_preview.webp
caption: Mount Aspiring National Park, South Island, New Zealand
class: post-template
author: fanpu
giscus_comments: true
description: "The choice of Adam's ε is often an afterthought where most people stick with the 1e-8 defaults, but depending on the scale of gradients and size of ε, this changes Adam to look like either sign SGD, or SGD with momentum with learning rate η/ε."
authors:
  - name: Fan Pu Zeng
    url: "https://fanpu.io"
toc: true
---

The canonical perception towards $$\varepsilon$$ in Adam/AdamW is a machine epsilon value to avoid numerical divide-by-zero errors.
However, when gradients become small enough (i.e during late-stage training),
this choice can actually influence the optimizer dynamics of what Adam is actually doing.

In this post, we see how Adam can behave differently as either sign descent with step size $\eta$ when gradients are much larger than $\varepsilon$,
or as SGD with momentum with learning rate $\eta / \varepsilon$ when gradients are much smaller than $\varepsilon$.

## Background

Let $$\hat{m}$$ and $$\hat{v}$$ be the bias-corrected momentum and second moment of
one coordinate, and $$\eta$$ the learning rate. Adam's step for that coordinate
is

$$
\Delta \theta = -\eta \frac{\hat{m}}{\sqrt{\hat{v}} + \varepsilon}.
$$

## Only $$\varepsilon$$ sees the gradient scale

Suppose we scale all gradients by some $$c > 0$$. Then $$\hat{m}$$ becomes
$$c \hat{m}$$ and $$\hat{v}$$ becomes $$c^2 \hat{v}$$, so the step becomes

$$
-\eta \frac{c \hat{m}}{c \sqrt{\hat{v}} + \varepsilon}
= -\eta \frac{\hat{m}}{\sqrt{\hat{v}} + \frac{\varepsilon}{c}}.
$$

This is the same step we would get with the original gradients and
$$\varepsilon / c$$ in place of $$\varepsilon$$. So the size of the gradients
only matters through $$\varepsilon$$.

## The two regimes in Adam

We can rewrite the step as

$$
-\eta \frac{\hat{m}}{\sqrt{\hat{v}} + \varepsilon}
= -\eta \frac{\hat{m}}{\sqrt{\hat{v}}} \cdot \frac{1}{1 + \frac{\varepsilon}{\sqrt{\hat{v}}}}.
$$

If the gradients of a coordinate maintain the same sign throughout steps, the first term 
$$\hat{m} / \sqrt{\hat{v}}$$ becomes $$\pm 1$$. The scale of the update is then

$$
\frac{1}{1 + r}, \qquad r = \frac{\varepsilon}{\sqrt{\hat{v}}}.
$$

So $$r$$ measures $$\varepsilon$$ against the coordinate's typical gradient size
$$\sqrt{\hat{v}}$$, and which side of 1 it falls on decides how Adam behaves.

**Case 1: $$\varepsilon \ll \sqrt{\hat{v}}$$, so $$r \ll 1$$.** Then
$$\varepsilon$$ has no influence, and the step has size about $$\eta$$ in the
gradient direction. This is close to sign SGD.

**Case 2: $$\varepsilon \gg \sqrt{\hat{v}}$$, so $$r$$ is large.** Then
$$1 + r \approx r$$, and the step becomes

$$
-\eta \frac{\hat{m}}{\sqrt{\hat{v}}} \cdot \frac{1}{1 + \frac{\varepsilon}{\sqrt{\hat{v}}}}
\approx -\eta \frac{\hat{m}}{\sqrt{\hat{v}}} \cdot \frac{\sqrt{\hat{v}}}{\varepsilon}
= -\eta \frac{\hat{m}}{\varepsilon},
$$

which is plain momentum SGD with learning rate $$\eta / \varepsilon$$.

## Seeing both regimes in a toy model

Here is Adam ($$\eta = 0.01$$) on a toy example of the bowl
$$L(\theta) = \frac{1}{2}(\theta_1^2 + 0.002\, \theta_2^2)$$, starting at
$$(1, 1)$$. $$\theta_1$$ is steep with large gradients, whereas $$\theta_2$$ is
flat with tiny gradients. This allows us to see the difference in optimizer dynamics
of the two coordinates in different regimes.

At the toy default of $$\varepsilon = 10^{-2}$$, $$\theta_1$$ (horizontal) behaves like sign descent and $$\theta_2$$ (vertical)
behaves like momentum SGD.

{% raw %}
<div class="eps-fig l-page" id="eps-fig" markdown="0">
  <style>
    .eps-fig { margin: 1.5rem 0; font-size: 0.9rem; color: var(--global-text-color);
      --eps-adam: var(--global-text-color); --eps-sign: #2f6fd6; --eps-sgd: #d1495b;
      --eps-sign-bg: rgba(47, 111, 214, 0.07); --eps-sgd-bg: rgba(209, 73, 91, 0.07); }
    html[data-theme="dark"] .eps-fig { --eps-sign: #7aa7ff; --eps-sgd: #ff7a8a;
      --eps-sign-bg: rgba(122, 167, 255, 0.10); --eps-sgd-bg: rgba(255, 122, 138, 0.10); }
    .eps-fig .eps-row { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem 0.75rem; margin-bottom: 0.4rem; }
    .eps-fig input[type="range"] { width: 260px; max-width: 60vw; accent-color: var(--global-theme-color); }
    .eps-fig .val { font-variant-numeric: tabular-nums; }
    .eps-fig .reset { border: 1px solid var(--global-divider-color); border-radius: 4px; background: var(--global-bg-color);
      color: var(--global-text-color); padding: 1px 10px; font-size: 0.85rem; cursor: pointer; }
    .eps-fig svg { width: 100%; height: auto; display: block; overflow: visible; }
    .eps-fig .grid { stroke: var(--global-divider-color); stroke-width: 1; }
    .eps-fig .axis { stroke: var(--global-text-color-light); stroke-width: 1; }
    .eps-fig text { fill: var(--global-text-color-light); font-size: 12px; }
    .eps-fig .adam { fill: none; stroke: var(--eps-adam); stroke-width: 6; stroke-opacity: 0.3; stroke-linecap: round; stroke-linejoin: round; }
    .eps-fig .sign { fill: none; stroke: var(--eps-sign); stroke-width: 1.5; stroke-dasharray: 5 4; }
    .eps-fig .sgd { fill: none; stroke: var(--eps-sgd); stroke-width: 1.5; stroke-dasharray: 5 4; }
    .eps-fig .rline { fill: none; stroke: var(--eps-adam); stroke-width: 2; }
    .eps-fig .rline.flat { stroke-dasharray: 7 4; }
    .eps-fig .bg-sign { fill: var(--eps-sign-bg); }
    .eps-fig .bg-sgd { fill: var(--eps-sgd-bg); }
    .eps-fig .one { stroke: var(--global-text-color-light); stroke-width: 1; }
    .eps-fig text.lab-sign { fill: var(--eps-sign); }
    .eps-fig text.halo { paint-order: stroke; stroke: var(--global-bg-color); stroke-width: 4px; stroke-linejoin: round; }
    .eps-fig text.lab-sgd { fill: var(--eps-sgd); }
    .eps-fig text.lab-line { fill: var(--global-text-color); }
    .eps-fig .start { fill: var(--global-text-color-light); }
    .eps-fig .dot-adam { fill: var(--eps-adam); fill-opacity: 0.45; }
    .eps-fig .dot-sign { fill: var(--eps-sign); }
    .eps-fig .dot-sgd { fill: var(--eps-sgd); }
    .eps-fig .legend { display: flex; flex-wrap: wrap; gap: 0.4rem 1.25rem; margin: 0.4rem 0; color: var(--global-text-color-light); }
    .eps-fig .legend span { display: inline-flex; align-items: center; gap: 0.4rem; }
    .eps-fig .sw { width: 22px; height: 0; border-top: 2px solid var(--eps-adam); }
    .eps-fig .sw.a { border-top-width: 6px; opacity: 0.3; border-radius: 3px; }
    .eps-fig .sw.s { border-top: 2px dashed var(--eps-sign); }
    .eps-fig .sw.g { border-top: 2px dashed var(--eps-sgd); }
    .eps-fig .readout { margin-top: 0.4rem; font-variant-numeric: tabular-nums; line-height: 1.6; }
    .eps-fig .panel-title { margin: 0.6rem 0 0.1rem; color: var(--global-text-color-light); font-size: 0.85rem; }
    .eps-fig .eps-panels { display: flex; flex-wrap: wrap; justify-content: center; gap: 0 2rem; }
    .eps-fig .eps-panel { flex: 1 1 340px; max-width: 480px; }
    @media (max-width: 576px) { .eps-fig svg text { font-size: 15px; } }
  </style>
  <div class="eps-row">
    <label for="eps-e">ε</label>
    <input id="eps-e" type="range" min="-6" max="1" step="0.25" value="-2">
    <span class="val" id="eps-e-val"></span>
    <button type="button" id="eps-reset" class="reset">Reset</button>
    <button type="button" id="eps-replay" class="reset">Replay</button>
  </div>
  <div class="legend">
    <span><i class="sw a"></i>Adam</span>
    <span><i class="sw s"></i>Adam with ε = 0 (≈ sign descent)</span>
    <span><i class="sw g"></i>momentum SGD, learning rate η/ε</span>
  </div>
  <div class="eps-panels">
    <div class="eps-panel">
      <div class="panel-title">Paths from (1, 1) to the minimum at the origin</div>
      <svg id="eps-traj" viewBox="0 0 480 340" role="img" aria-label="Paths of Adam, Adam with epsilon zero, and momentum SGD on a two-dimensional quadratic."></svg>
    </div>
    <div class="eps-panel">
      <div class="panel-title">Which regime each coordinate is in: <i>r</i> = ε/√v̂</div>
      <svg id="eps-r" viewBox="0 0 480 340" role="img" aria-label="The ratio r of epsilon to the square root of v-hat for each coordinate, on a log scale, with the regions r below 1 and above 1 shaded."></svg>
    </div>
  </div>
  <div class="readout" id="eps-ro"></div>
</div>
<script>
(function () {
  var NS = "http://www.w3.org/2000/svg";
  var MAXT = 3000000, TOL = 0.01, DUR = 6000, ETA = 0.01, B1 = 0.9, B2 = 0.999, H = [1, 0.002], TH0 = [1, 1];
  var trajSvg = document.getElementById("eps-traj"), rSvg = document.getElementById("eps-r");
  var eIn = document.getElementById("eps-e"), ro = document.getElementById("eps-ro");
  var sim = null, TN = 10, TEND = 10, anim = null, seen = false;

  function el(svg, tag, attrs, text) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    svg.appendChild(e);
    return e;
  }
  function clear(svg) { while (svg.firstChild) svg.removeChild(svg.firstChild); }
  function sup(e) { return String(e).replace(/-/g, "⁻").replace(/\d/g, function (d) { return "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]; }); }
  function fmt(x) {
    var e = Math.floor(Math.log10(Math.abs(x)) + 1e-9), m = x / Math.pow(10, e);
    if (e >= -2 && e <= 2) return (+x.toPrecision(2)).toString();
    return (Math.abs(m - 1) < 0.05 ? "" : m.toFixed(1) + " × ") + "10" + sup(e);
  }
  function stepLabel(t) { return t >= 1e6 ? t / 1e6 + "M" : t >= 1e3 ? t / 1e3 + "k" : String(t); }

  // mode: "adam", "sign" (eps = 0) or "sgd" (step = -eta * mhat / eps).
  // Runs until within TOL of the minimum (max norm), divergence, or MAXT steps. The path keeps a
  // point [t, x, y] each time it has moved 0.003, and r is kept at roughly log-spaced steps.
  function run(mode, eps) {
    var th = TH0.slice(), m = [0, 0], v = [0, 0], b1t = 1, b2t = 1, sv = [0, 0];
    var pts = [[0, th[0], th[1]]], lx = th[0], ly = th[1], rs = [], next = 1, diverged = false, t;
    for (t = 1; t <= MAXT; t++) {
      b1t *= B1; b2t *= B2;
      for (var i = 0; i < 2; i++) {
        var g = H[i] * th[i];
        m[i] = B1 * m[i] + (1 - B1) * g;
        v[i] = B2 * v[i] + (1 - B2) * g * g;
        var mh = m[i] / (1 - b1t);
        sv[i] = Math.sqrt(v[i] / (1 - b2t));
        th[i] += mode === "adam" ? -ETA * mh / (sv[i] + eps) : mode === "sign" ? (sv[i] > 0 ? -ETA * mh / sv[i] : 0) : -ETA * mh / eps;
      }
      if (!(Math.abs(th[0]) < 1e6 && Math.abs(th[1]) < 1e6)) { diverged = true; break; }
      var fin = Math.abs(th[0]) < TOL && Math.abs(th[1]) < TOL;
      if (fin || Math.abs(th[0] - lx) + Math.abs(th[1] - ly) > 0.003) { lx = th[0]; ly = th[1]; pts.push([t, lx, ly]); }
      if (fin || t >= next) { rs.push([t, eps / sv[0], eps / sv[1]]); next = Math.max(t + 1, t * 1.004); }
      if (fin) break;
    }
    var steps = Math.min(t, MAXT);
    return { pts: pts, rs: rs, steps: steps, done: !diverged && t <= MAXT, diverged: diverged };
  }

  // Path panel: equal aspect, theta2 in [-0.25, 1.15].
  var TW = 480, TH = 340, tm = { l: 44, r: 12, t: 10, b: 36 };
  var Y0 = -0.25, Y1 = 1.15, sc = (TH - tm.t - tm.b) / (Y1 - Y0), X1 = 1.2, X0 = X1 - (TW - tm.l - tm.r) / sc;
  function tx(x) { return tm.l + (x - X0) * sc; }
  function ty(y) { return TH - tm.b - (y - Y0) * sc; }
  function cl(v, a, b) { return Math.max(a, Math.min(b, v)); }
  function drawTraj(S) {
    clear(trajSvg);
    var defs = el(trajSvg, "defs", {}), cp = document.createElementNS(NS, "clipPath"), cr = document.createElementNS(NS, "rect");
    cp.setAttribute("id", "eps-clip"); defs.appendChild(cp);
    cr.setAttribute("x", tm.l); cr.setAttribute("y", tm.t); cr.setAttribute("width", TW - tm.l - tm.r); cr.setAttribute("height", TH - tm.t - tm.b);
    cp.appendChild(cr);
    var gx, gy;
    for (gx = Math.ceil(X0 * 2) / 2; gx <= X1 + 1e-9; gx += 0.5) {
      el(trajSvg, "line", { class: "grid", x1: tx(gx), x2: tx(gx), y1: ty(Y0), y2: ty(Y1) });
      el(trajSvg, "text", { x: tx(gx), y: ty(Y0) + 16, "text-anchor": "middle" }, (+gx.toFixed(1)).toString());
    }
    for (gy = 0; gy <= 1 + 1e-9; gy += 0.5) {
      el(trajSvg, "line", { class: "grid", x1: tx(X0), x2: tx(X1), y1: ty(gy), y2: ty(gy) });
      el(trajSvg, "text", { x: tx(X0) - 8, y: ty(gy) + 4, "text-anchor": "end" }, (+gy.toFixed(1)).toString());
    }
    el(trajSvg, "text", { x: tx((X0 + X1) / 2), y: TH - 4, "text-anchor": "middle" }, "θ₁ (steep)");
    el(trajSvg, "text", { x: 12, y: ty((Y0 + Y1) / 2), "text-anchor": "middle", transform: "rotate(-90 12 " + ty((Y0 + Y1) / 2) + ")" }, "θ₂ (flat)");
    el(trajSvg, "path", { class: "axis", d: "M" + (tx(0) - 5) + " " + (ty(0) - 5) + "l10 10m0 -10l-10 10" });
    el(trajSvg, "circle", { class: "start", cx: tx(TH0[0]), cy: ty(TH0[1]), r: 3.5 });
    var g = el(trajSvg, "g", { "clip-path": "url(#eps-clip)" });
    [["adam", "adam"], ["sgd", "sgd"], ["sign", "sign"]].forEach(function (p) {
      var r = sim[p[0]];
      if (r.diverged) return;
      var d = "", x = 0, y = 0;
      for (var i = 0; i < r.pts.length && r.pts[i][0] <= S; i++) {
        x = tx(cl(r.pts[i][1], X0 - 0.5, X1 + 0.5)); y = ty(cl(r.pts[i][2], Y0 - 0.5, Y1 + 0.5));
        d += (i ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1);
      }
      var e = document.createElementNS(NS, "path");
      e.setAttribute("class", p[1]); e.setAttribute("d", d); g.appendChild(e);
      var dot = document.createElementNS(NS, "circle");
      dot.setAttribute("class", "dot-" + p[1]); dot.setAttribute("cx", x); dot.setAttribute("cy", y); dot.setAttribute("r", p[1] === "adam" ? 5 : 3.5);
      g.appendChild(dot);
    });
    el(trajSvg, "text", { class: "lab-line", x: TW - tm.r - 6, y: tm.t + 16, "text-anchor": "end" }, "step " + Math.round(Math.min(S, TEND)).toLocaleString("en-US"));
    el(trajSvg, "line", { class: "axis", x1: tx(X0), x2: tx(X1), y1: ty(Y0), y2: ty(Y0) });
    el(trajSvg, "line", { class: "axis", x1: tx(X0), x2: tx(X0), y1: ty(Y0), y2: ty(Y1) });
  }

  // r panel: log10 r in [-6, 4], small r (sign descent) at the top, against step on a log axis.
  var RW = 480, RH = 340, rm = { l: 44, r: 64, t: 10, b: 36 }, L0 = -6, L1 = 4;
  function rx(t) { return rm.l + Math.log10(Math.max(1, t)) / Math.log10(TN) * (RW - rm.l - rm.r); }
  function ry(l) { return rm.t + (cl(l, L0, L1) - L0) / (L1 - L0) * (RH - rm.t - rm.b); }
  function drawR(S) {
    clear(rSvg);
    var xl = rm.l, xr = RW - rm.r, i, t;
    el(rSvg, "rect", { class: "bg-sgd", x: xl, y: ry(0), width: xr - xl, height: ry(L1) - ry(0) });
    el(rSvg, "rect", { class: "bg-sign", x: xl, y: ry(L0), width: xr - xl, height: ry(0) - ry(L0) });
    for (var e = L0; e <= L1; e += 2) {
      el(rSvg, "line", { class: "grid", x1: xl, x2: xr, y1: ry(e), y2: ry(e) });
      el(rSvg, "text", { x: xl - 8, y: ry(e) + 4, "text-anchor": "end" }, e === 0 ? "1" : "10" + sup(e));
    }
    for (t = 1; t <= TN; t *= 10) {
      el(rSvg, "line", { class: "grid", x1: rx(t), x2: rx(t), y1: ry(L0), y2: ry(L1) });
      el(rSvg, "text", { x: rx(t), y: RH - rm.b + 16, "text-anchor": "middle" }, stepLabel(t));
    }
    el(rSvg, "line", { class: "one", x1: xl, x2: xr, y1: ry(0), y2: ry(0) });
    el(rSvg, "text", { x: (xl + xr) / 2, y: RH - 4, "text-anchor": "middle" }, "step (log scale)");
    el(rSvg, "text", { x: 12, y: ry(0), "text-anchor": "middle", transform: "rotate(-90 12 " + ry(0) + ")" }, "r = ε/√v̂");
    var rs = sim.adam.rs, n = 0;
    while (n < rs.length && rs[n][0] <= S) n++;
    if (n > 0) {
      var ly = [];
      for (i = 0; i < 2; i++) {
        var d = "";
        for (t = 0; t < n; t++) d += (t ? "L" : "M") + rx(rs[t][0]).toFixed(1) + " " + ry(Math.log10(rs[t][i + 1])).toFixed(1);
        el(rSvg, "path", { class: "rline" + (i ? " flat" : ""), d: d });
        ly.push(ry(Math.log10(rs[n - 1][i + 1])) + 4);
      }
      // Keep the two end labels at least 14 units apart; the flat one goes on top when tied.
      if (Math.abs(ly[0] - ly[1]) < 14) { var mid = (ly[0] + ly[1]) / 2, up = ly[1] <= ly[0] ? 1 : 0; ly[up] = mid - 7; ly[1 - up] = mid + 7; }
      var over = Math.max(ly[0], ly[1]) - (RH - rm.b - 4);
      if (over > 0) { ly[0] -= over; ly[1] -= over; }
      for (i = 0; i < 2; i++) el(rSvg, "text", { class: "lab-line halo", x: rx(rs[n - 1][0]) + 6, y: ly[i] }, i ? "θ₂ flat" : "θ₁ steep");
    }
    el(rSvg, "text", { class: "lab-sgd halo", x: xl + 8, y: ry(L1) - 8 }, "momentum SGD regime");
    el(rSvg, "text", { class: "lab-sign halo", x: xl + 8, y: ry(L0) + 16 }, "sign-descent regime");
    el(rSvg, "line", { class: "axis", x1: xl, x2: xr, y1: ry(L1), y2: ry(L1) });
    el(rSvg, "line", { class: "axis", x1: xl, x2: xl, y1: ry(L0), y2: ry(L1) });
  }

  function draw(S) { drawTraj(S); drawR(S); }
  function simulate() {
    var eps = Math.pow(10, +eIn.value);
    document.getElementById("eps-e-val").textContent = "= " + fmt(eps);
    sim = { eps: eps, adam: run("adam", eps), sign: run("sign", eps), sgd: run("sgd", eps) };
    TN = 10;
    ["adam", "sign", "sgd"].forEach(function (k) { if (!sim[k].diverged) TN = Math.max(TN, sim[k].steps); });
    TEND = TN;
    TN = Math.pow(10, Math.ceil(Math.log10(TN)));
    function steps(r) { return r.diverged ? "never" : r.done ? r.steps.toLocaleString("en-US") : "more than " + MAXT.toLocaleString("en-US"); }
    var s = "Steps to get within " + TOL + " of the minimum: " + steps(sim.adam) + " for Adam, " + steps(sim.sign) + " for sign descent (ε = 0) and " + steps(sim.sgd) + " for momentum SGD.";
    if (sim.sgd.diverged) s += "<br>Momentum SGD with learning rate η/ε = " + fmt(ETA / eps) + " diverges on this loss, so its path is not drawn.";
    ro.innerHTML = s;
  }
  // Play the runs with time on a log scale, so step S = TN^u - 1 at progress u.
  function play() {
    if (anim) cancelAnimationFrame(anim);
    var t0 = null;
    function frame(now) {
      if (t0 === null) t0 = now;
      var u = Math.min(1, (now - t0) / DUR);
      draw(Math.pow(TEND + 1, u) - 1);
      anim = u < 1 ? requestAnimationFrame(frame) : null;
    }
    anim = requestAnimationFrame(frame);
  }
  function update() { simulate(); if (seen) play(); else draw(TN); }

  var pending = false;
  eIn.addEventListener("input", function () {
    if (pending) return;
    pending = true;
    requestAnimationFrame(function () { pending = false; update(); });
  });
  document.getElementById("eps-reset").addEventListener("click", function () { eIn.value = eIn.defaultValue; update(); });
  document.getElementById("eps-replay").addEventListener("click", function () { seen = true; play(); });
  update();
  if ("IntersectionObserver" in window) {
    var io = new IntersectionObserver(function (es) {
      if (es[0].isIntersecting && !seen) { seen = true; play(); io.disconnect(); }
    }, { threshold: 0.5 });
    io.observe(trajSvg);
  } else { seen = true; }
})();
</script>
{% endraw %}
