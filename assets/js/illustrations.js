// The Secret History of Light. Capture layout once on the page. Draw a complete
// frame off the UI thread, including the masks that keep type and controls clear.
"use strict";

const sleepWidth = 137, eclipseRadius = 185;

(() => {
  if (typeof document === "undefined") {
    const plates = {};
    const surface = new OffscreenCanvas(1, 1);
    self.onmessage = ({data}) => {
      Object.assign(plates, data.images);
      drawPage(surface, data.layout, plates);
      const frame = surface.transferToImageBitmap();
      self.postMessage(frame, [frame]);
    };
    return;
  }

  const $ = (selector) => document.querySelector(selector);
  const script = new URL(document.currentScript.src);
  const screenPaper = matchMedia("screen and (forced-colors: none)");
  const page = $(".page");
  const home = !!$(".landing-hero");
  const manual = !!$(".manual-index");
  const stocks = !!$(".register-hero");
  const releases = !!$("[data-release-index]");
  const sheet = !!$(".sheet");

  function box(el) {
    const b = el.getBoundingClientRect();
    return {x: b.x, y: b.y + scrollY, r: b.right, b: b.bottom + scrollY, w: b.width, h: b.height};
  }

  function endOfText(query) {
    const range = document.createRange();
    const walker = document.createTreeWalker($(query), NodeFilter.SHOW_TEXT);
    let right = 0, node;
    while ((node = walker.nextNode())) {
      if (!node.textContent.trim()) {
        continue;
      }
      range.selectNodeContents(node);
      for (const rect of range.getClientRects()) {
        right = Math.max(right, rect.right);
      }
    }
    return right;
  }

  function measure(width, height) {
    const boxes = {}, ends = {};
    const anchors = [".site-head", ".site-foot", "main"];
    if (home) {
      anchors.push(".comparison", ".landing-modules", ".chain-card", ".stock-pictures", ".release-cards",
                   "h1", ".chain-lede", ".chain .section-head", "#stocks-title", ".lede", ".ruler");
      for (const q of ["h1", ".kicker", ".chain-lede", "#chain-title", "#notes-title", ".lede"]) {
        ends[q] = endOfText(q);
      }
    } else if (releases) {
      ends.h1 = endOfText("h1");
    }
    if (manual) anchors.push(".manual-index");
    for (const q of anchors) {
      boxes[q] = box($(q));
    }

    const opaque =
        ".landing-module,.release-card,.manual-chapter,.chain-card,.stock-pictures,.comparison,.sheet,.chapter-layout,.register-area";
    const blocks = [...document.querySelectorAll(opaque)].map((el) => ({
      ...box(el), fade: el.matches(".chapter-layout,.register-area"),
    }));
    const clear = [];
    const nav = [...document.querySelectorAll(".site-nav > *")].map(box);
    if (nav.length) {
      clear.push([nav[0].x - 7, nav[0].y - 4, nav.at(-1).r - nav[0].x + 14, nav[0].h + 8, 11]);
    }
    const texts = document.createTreeWalker(page, NodeFilter.SHOW_TEXT);
    const range = document.createRange();
    const pad = width < 641 ? 5 : 10;
    let node;
    while ((node = texts.nextNode())) {
      if (!node.textContent.trim() ||
          node.parentElement.closest(opaque + ",script,style,svg,.site-mark,.site-download")) {
        continue;
      }
      range.selectNodeContents(node);
      for (const b of range.getClientRects()) {
        if (b.width && b.height) {
          const extra = node.parentElement.closest("h1") ? 2 : 0;
          clear.push([b.x - pad - extra, b.y + scrollY - pad, b.width + 2 * (pad + extra), b.height + pad * 2, 9]);
        }
      }
    }
    for (const el of document.querySelectorAll(
             ".ruler,.site-source,.marker,.chapter-squares i,.site-mark,.site-download")) {
      const {x, y, w, h} = box(el);
      clear.push([x - 4, y - 4, w + 8, h + 8, 6]);
    }
    return {width, height, density: devicePixelRatio, home, manual, stocks, releases, sheet, boxes, ends, blocks, clear};
  }

  const canvas = document.createElement("canvas");
  canvas.hidden = true;
  canvas.className = "illustration";
  canvas.setAttribute("aria-hidden", "true");
  const plates = {};
  const remaining = new Set(home ? ["sleep", "descent", "imago", "witness"] : manual ? ["sleep"] : []);
  const nearby = new Set();
  let worker, pending = {}, stopped = false, loading = 0;
  let layout, drawing, displayed, regions, canRedraw = sheet;
  let resizeTimer, animationFrame, idleTimer;
  let quietAt = 0, pendingSince = null, firstAttempt = null;
  let sampleTop = 0, sampleTime = 0, sweepingUntil = 0;
  const observer = new ResizeObserver(resize);

  function stop() {
    stopped = true;
    clearTimeout(resizeTimer);
    clearTimeout(idleTimer);
    cancelAnimationFrame(animationFrame);
    worker?.terminate();
    if (worker) {
      for (const bitmap of Object.values(pending)) bitmap.close();
    }
    pending = {};
    observer.disconnect();
    window.removeEventListener("scroll", onScroll);
    window.removeEventListener("resize", resize);
    screenPaper.removeEventListener("change", refresh);
    document.body.classList.remove("illustrated");
    canvas.remove();
  }

  function current(snapshot) {
    return snapshot && snapshot.width === document.documentElement.clientWidth &&
        snapshot.height === box(page).h && snapshot.density === devicePixelRatio;
  }

  function resize() {
    clearTimeout(resizeTimer);
    if (!canvas.hidden && !current(displayed)) canvas.hidden = true;
    resizeTimer = setTimeout(() => {
      resizeTimer = 0;
      refresh();
    }, 80);
  }

  function refresh() {
    if (stopped || resizeTimer || !screenPaper.matches) return;
    try {
      if (!current(layout)) {
        const width = document.documentElement.clientWidth, height = box(page).h;
        if (!width || !height) return;
        if (!canvas.hidden) canvas.hidden = true;
        layout = measure(width, height);
        regions = plateRegions(layout);
      }
      if (displayed === layout && canvas.hidden) canvas.hidden = false;
      schedule();
    } catch (error) {
      stop();
      console.warn("Could not measure the page illustration.", error);
    }
  }

  function onScroll() {
    const now = performance.now();
    if (now >= quietAt) sweepingUntil = now + 140;
    quietAt = now + 140;
    // Only unfinished work needs another visibility check. Never measure
    // text, change layout or start a drawing from the input handler.
    if (remaining.size || pendingSince !== null) schedule();
  }

  function schedule() {
    if (stopped || !layout || animationFrame) return;
    animationFrame = requestAnimationFrame(update);
  }

  function display(frame) {
    const snapshot = drawing;
    drawing = null;
    if (stopped || !screenPaper.matches || snapshot !== layout || !current(snapshot)) {
      frame?.close();
      // The worker already owns the new images. Even if the dimensions
      // are unchanged after printing, the installed frame lacks them.
      displayed = null;
      if (!canvas.hidden) canvas.hidden = true;
      refresh();
      return;
    }
    if (frame) {
      try {
        canvas.width = frame.width;
        canvas.height = frame.height;
        canvas.getContext("bitmaprenderer").transferFromImageBitmap(frame);
      } catch (error) {
        frame.close();
        stop();
        console.warn("Could not display the page illustration.", error);
        return;
      }
    }
    displayed = snapshot;
    document.body.classList.add("illustrated");
    if (canvas.hidden) canvas.hidden = false;
    if (pendingSince !== null) schedule();
  }

  function update() {
    animationFrame = 0;
    clearTimeout(idleTimer);
    if (stopped || resizeTimer || !screenPaper.matches) return;
    const now = performance.now(), moving = now < quietAt;
    const top = scrollY, bottom = top + innerHeight;
    // At reading speed prioritize visible plates. During a sweep of more
    // than one viewport per second, hold back requests for brief crossings.
    // A pause or a plate remaining in view ends that wait independently.
    const elapsed = now - sampleTime;
    if (!moving || elapsed >= 50) {
      if (moving && Math.abs(top - sampleTop) * 1000 > innerHeight * elapsed) sweepingUntil = quietAt;
      sampleTime = now;
      sampleTop = top;
    }
    for (const area of Object.values(regions)) {
      if (!area.covered && area.top < bottom && area.bottom > top) {
        area.entered ??= now;
      } else {
        area.entered = null;
      }
    }
    const wanted = (name) => {
      const area = regions[name];
      return !area || (area.entered != null && (now >= sweepingUntil || now - area.entered >= 900));
    };
    if (remaining.size) {
      const margin = home && moving ? Math.max(600, innerHeight) : 600;
      for (const name of remaining) {
        const area = regions[name];
        if (area.top < bottom + margin && area.bottom > top - margin) nearby.add(name);
        if (wanted(name) || (!loading && area.entered != null)) request(name, "auto");
      }
      if (!loading && nearby.size) {
        const next = [...nearby].find((name) => !regions[name].covered);
        request(next ?? nearby.values().next().value);
      }
      if (moving && remaining.size) idleTimer = setTimeout(schedule, quietAt - now);
    }

    // Once the renderer owns a plate it can rebuild a changed or rejected
    // frame immediately, even if an offscreen plate also arrived.
    const needsLayout = canRedraw && displayed !== layout;
    if (drawing || (pendingSince === null && !needsLayout)) return;
    // Give the foreground its first presentation and queued input a turn.
    if (!displayed && window.PerformanceObserver?.supportedEntryTypes?.includes("paint")) {
      firstAttempt ??= now;
      const paint = performance.getEntriesByName("first-contentful-paint", "paint")[0];
      if ((!paint || now - paint.startTime < 50) && now - firstAttempt < 500) {
        schedule();
        return;
      }
    }
    // Keep fast crossings from competing for bandwidth. Once decoded,
    // visible Home art need not wait for scrolling to stop on the worker.
    // The synchronous fallback still needs a quiet window on the UI thread.
    const progressive = home && !!worker;
    const ready = progressive ? (name) => regions[name].entered != null : wanted;
    if (!needsLayout && !Object.keys(pending).some(ready)) {
      const batch = pendingSince + 80;
      const due = progressive ? batch : Math.min(Math.max(quietAt, batch), pendingSince + 3000);
      if (now < due) {
        clearTimeout(idleTimer);
        idleTimer = setTimeout(schedule, due - now);
        return;
      }
    }
    redraw();
  }

  // Pending images belong to the page up to this transfer. A later
  // arrival joins the next frame after the current snapshot completes.
  function redraw() {
    try {
      drawing = layout;
      canRedraw = true;
      pendingSince = null;
      if (worker) {
        worker.postMessage({layout, images: pending}, Object.values(pending));
        pending = {};
      } else {
        Object.assign(plates, pending);
        pending = {};
        drawPage(canvas, layout, plates);
        display();
      }
    } catch (error) {
      stop();
      console.warn("Could not draw the page illustration.", error);
    }
  }

  async function request(name, priority = "low") {
    remaining.delete(name);
    nearby.delete(name);
    loading++;
    const image = new Image();
    image.fetchPriority = priority;
    image.src = new URL("../plates/" + name + ".png" + script.search, script);
    try {
      await image.decode();
      if (stopped) return;
      const plate = worker ? await createImageBitmap(image) : image;
      if (stopped) {
        if (worker) plate.close();
        return;
      }
      pending[name] = plate;
      pendingSince ??= performance.now();
    } catch (error) {
      console.warn("Could not load illustration plate " + name, error);
      if (!home && !manual) stop();
    } finally {
      loading--;
      schedule();
    }
  }

  async function start() {
    document.body.append(canvas);
    if (getComputedStyle(canvas).position !== "absolute") {
      stop();
      return;
    }
    const first = home || manual ? "breath" : stocks ? "imago" : releases ? "descent" : "witness";
    if (!sheet) request(first);
    if (window.Worker && window.OffscreenCanvas && window.createImageBitmap &&
        window.ImageBitmapRenderingContext) {
      try {
        worker = new Worker(script);
        worker.onmessage = ({data}) => display(data);
        worker.onerror = stop;
      } catch {
        // Drawing locally is still possible when workers are unavailable.
      }
    }
    canvas.addEventListener("contextlost", stop, {once: true});
    window.addEventListener("scroll", onScroll, {passive: true});
    await document.fonts.ready;
    if (stopped) return;
    observer.observe(page);
    window.addEventListener("resize", resize);
    screenPaper.addEventListener("change", refresh);
    refresh();
  }

  if (screenPaper.matches) {
    start();
  } else {
    screenPaper.addEventListener("change", start, {once: true});
  }
})();

function plateRegions(layout) {
  const box = (selector) => layout.boxes[selector];
  if (layout.manual) {
    const y = box(".site-foot").y - 148;
    return {breath: {top: 0, bottom: box(".manual-index").y}, sleep: {top: y - 41, bottom: y + 41}};
  }
  if (!layout.home) return {};
  const photo = box(".comparison");
  const {cx, cy, er, dy, descentSize, my, mothSize, ey, eyeSize} = homeGeometry(layout);
  const half = er / eclipseRadius * sleepWidth / 2;
  const inset = half + 12;
  const covered = cx - inset > photo.x && cx + inset < photo.r && cy - inset > photo.y && cy + inset < photo.b;
  // Conservative vertical bounds in drawing units. Imago is 404 × 202
  // and tilts by up to 0.153 radians. Witness is 262 × 87 1/3.
  return {
    breath: {top: 0, bottom: photo.y},
    sleep: {top: cy - half, bottom: cy + half, covered},
    descent: {top: dy - 1, bottom: dy + 230 * descentSize},
    imago: {top: my - 132 * mothSize, bottom: my + 132 * mothSize},
    witness: {top: ey - 44 * eyeSize, bottom: ey + 44 * eyeSize},
  };
}

// The request queue and the drawing use the same positions, including
// the gaps above the Stocks and Release Notes headings.
function homeGeometry(layout) {
  const {min, max} = Math;
  const {width: pageWidth, boxes, ends} = layout;
  const box = (selector) => boxes[selector];
  const endOfText = (selector) => ends[selector];
  const contentLeft = box(".site-head").x, contentRight = pageWidth - contentLeft;
  const photo = box(".comparison"), modules = box(".landing-modules");
  const stages = box(".chain-card"), stocks = box(".stock-pictures"), releases = box(".release-cards");
  const columns = modules.y < photo.y;
  const ceiling = max(photo.b, modules.b);
  const cx = contentLeft + (contentRight - contentLeft) * 0.51, cy = (photo.y + ceiling) * 0.5;
  const er = min(232, (ceiling - photo.y) * 0.31, (contentRight - contentLeft) * 0.202);
  const space = contentRight - endOfText(".chain-lede");
  const descentSize = columns ? min((stages.y - ceiling) / 301, (space - 18) / 550) :
                                min((box(".chain-lede").y - ceiling - 16) / 296,
                                    (contentRight - endOfText("#chain-title") + 11) / 535);
  const dx = columns  ? contentRight - 267 * descentSize :
      pageWidth < 710 ? contentRight - 270 * descentSize :
                        contentRight - 304 * descentSize;
  let dy = columns ? min(modules.b + 1, ceiling - 1) : ceiling - 2;
  // Keep the existing horizontal rule away from the closed eyes.
  const baseline = box(".chain .section-head").b;
  if (columns && baseline - dy < 207 * descentSize) {
    dy = min(stages.y - 296 * descentSize, baseline - 107 * descentSize);
  }
  const wall = stages.b;
  const mothSize = columns ? min(1.07, (stocks.y - wall - 25) / 238) :
      pageWidth < 601      ? 0.421 * pageWidth / 404 :
                             min(0.71, (box("#stocks-title").y - wall - 8) / 209);
  const mx = pageWidth < 601 ? contentRight - 184 * mothSize :
      pageWidth < 1101       ? contentRight - 222 * mothSize :
                               contentLeft + (contentRight - contentLeft) * 0.694;
  const my = pageWidth < 601 ? box("#stocks-title").y - 10 :
      pageWidth < 1101       ? wall + 120 * mothSize :
                               wall + (stocks.y - wall) * 0.46;
  const eyeSize =
      min(1.12, (releases.y - stocks.b - 8) / 107, (contentRight - endOfText("#notes-title")) / 284);
  const ex = pageWidth < 735 ? contentRight - 137 * eyeSize :
                               contentLeft + (contentRight - contentLeft) * 0.546,
        ey = (stocks.b + releases.y) * 0.5;
  return {columns, ceiling, cx, cy, er, dx, dy, descentSize, mx, my, mothSize, ex, ey, eyeSize};
}

function drawPage(canvas, layout, plates) {
  const {PI, sin, cos, sqrt, abs, min, max, floor, round, atan2, hypot} = Math;
  const tau = PI * 2;
  const {width: pageWidth, height: pageHeight, home, boxes, ends} = layout;
  const box = (selector) => boxes[selector];
  const endOfText = (selector) => ends[selector];
  const contentLeft = box(".site-head").x;
  const contentRight = pageWidth - contentLeft;
  const small = pageWidth < 641;
  // Home has thousands of strokes. Rasterize that layer in the worker
  // before submitting the full-size image and final passes to the GPU.
  const separate = home && typeof document === "undefined";
  const raster = separate ? {willReadFrequently: true} : undefined;
  const surface = () => typeof document === "undefined" ? new OffscreenCanvas(1, 1) : document.createElement("canvas");
  let seed = 779;
  const paper = "#f4f3ef", pearl = "#fbf7ea", ink = "#343e36", green = "#526458";
  const moss = "#83907a", mist = "#c8cfbf", straw = "#e6ce9e", gold = "#b67d30";
  const warm = "#8b704b", rust = "#b44f2c", line = "#675f50";
  const alpha = (color, opacity) =>
      color + round(255 * min(1, max(0, opacity))).toString(16).padStart(2, "0");
  const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  const mix = (a, b, t) => a + (b - a) * t;
  const clamp = (x, a, b) => min(b, max(a, x));

  function beginTransform(x, y, scale = 1, angle = 0, opacity = 1, flip = 1) {
    context.save();
    context.translate(x, y);
    context.rotate(angle);
    context.scale(scale * flip, scale);
    context.globalAlpha *= opacity;
  }
  const endTransform = () => context.restore();

  function drawPath(path, fill, stroke, width = 0.72) {
    if (typeof path === "string") {
      path = new Path2D(path);
    }
    if (fill) {
      context.fillStyle = fill;
      context.fill(path);
    }
    if (stroke) {
      context.lineWidth = width;
      context.strokeStyle = stroke;
      context.stroke(path);
    }
  }

  function path(points) {
    const p = new Path2D();
    p.moveTo(...points[0]);
    for (let i = 1; i < points.length; i++) {
      p.lineTo(...points[i]);
    }
    return p;
  }

  function pane(points, fill, stroke = line, width = 0.72) {
    const p = path(points);
    p.closePath();
    drawPath(p, fill, stroke, width);
  }
  const trace = (points, k, w = 0.72) => drawPath(path(points), null, k, w);
  const rule = (x, y, u, v, k, w = 0.72) => trace([[x, y], [u, v]], k, w);
  const square = (x, y, w, h, fill, k, sw = 0.72) => {
    const p = new Path2D();
    p.rect(x, y, w, h);
    drawPath(p, fill, k, sw);
  };

  function arc(x, y, r, from, to, k, w = 0.72) {
    const p = new Path2D();
    p.arc(x, y, r, from, to);
    drawPath(p, null, k, w);
  }

  function disc(x, y, r, fill, k, w = 0.72) {
    const p = new Path2D();
    p.arc(x, y, r, 0, tau);
    drawPath(p, fill, k, w);
  }

  function gradient(g, stops) {
    for (const [t, color] of stops) {
      g.addColorStop(t, color);
    }
    return g;
  }
  const linear = (x, y, u, v, ...stops) => gradient(context.createLinearGradient(x, y, u, v), stops);

  function wash(x, y, rx, ry, color, strength) {
    beginTransform(x, y);
    context.scale(rx, ry);
    square(-1, -1, 2, 2, gradient(context.createRadialGradient(0, 0, 0, 0, 0, 1), [
      [0, alpha(color, strength)], [0.45, alpha(color, strength * 0.54)], [1, alpha(color, 0)]
    ]));
    endTransform();
  }

  function glint(x, y, r, k) {
    pane(
        [
          [x, y - r], [x + 0.12 * r, y - r * 0.13], [x + 0.48 * r, y], [x + 0.12 * r, y + 0.13 * r],
          [x, y + r], [x - 0.12 * r, y + 0.13 * r], [x - 0.48 * r, y], [x - 0.12 * r, y - 0.13 * r]
        ],
        k, null);
  }

  function dust(x, y, rx, ry, count) {
    for (let i = 0; i < count; i++) {
      const theta = random() * tau, d = sqrt(random());
      const a = x + rx * d * cos(theta), b = y + ry * d * sin(theta);
      const s = 0.4 + random() ** 3 * 1.6;
      const k = alpha([warm, gold, rust, green][i % 4], 0.15 + random() * 0.62);
      if (i % 9 === 1) {
        glint(a, b, s * 2.7, k);
      } else if (i % 3 === 0) {
        square(a, b, s, s, k);
      } else {
        disc(a, b, 0.44 * s, k);
      }
    }
  }

  function plate(name, x, y, width, opacity = 1, angle = 0) {
    const image = plates[name];
    if (!image) return;
    beginTransform(x, y, 1, angle, opacity);
    const h = width * image.height / image.width;
    context.drawImage(image, -width / 2, -h / 2, width, h);
    endTransform();
  }

  // The eyespot recurs at four different orders of magnification.
  function sun(x, y, r, detail = true) {
    beginTransform(x, y, r / 25);
    wash(0, 0, 86, 86, straw, 0.57);
    disc(0, 0, 33, paper, alpha(gold, 0.64), 0.8);
    for (const n of [26, 28, 30]) {
      disc(0, 0, n, null, n === 28 ? gold : ink, n === 28 ? 1.5 : 0.65);
    }
    const g = linear(-22, -17, 16, 24, [0, "#25382f"], [0.58, ink], [1, "#685638"]);
    disc(0, 0, 24, g);
    for (let i = -22; i < 24; i += 1.55) {
      const l = sqrt(24 * 24 - i * i);
      rule(-l, i, l, i, alpha(straw, 0.28), 0.45);
    }
    arc(0, 0, 22.7, 0.1, 2.77, straw, 1.35);
    arc(0, 0, 20.8, 0.37, 2.58, gold, 0.69);
    glint(0, 0, 8, pearl);
    if (detail) {
      for (let i = 0; i < 96; i++) {
        beginTransform(0, 0, 1, i * tau / 96);
        rule(
            0, -32, 0,
            -(i % 12 === 0    ? 44 :
                  i % 3 === 0 ? 39 :
                                35),
            i % 3 === 0 ? gold : line, i % 3 === 0 ? 0.85 : 0.57);
        endTransform();
      }
      arc(0, 0, 41, PI, PI * 1.7, green);
      arc(0, 0, 41, -0.5, 1.4, warm);
      for (const s of [-1, 1]) {
        rule(0, s * 30, 0, s * 78, alpha(warm, 0.85));
        pane([[-2, s * 49], [0, s * 42], [2, s * 49], [0, s * 56]], gold, warm, 0.6);
        disc(0, s * 72, 1.5, rust);
      }
    }
    endTransform();
  }

  // Alternating pairs of scales. The central strut splits into chevrons,
  // clear panes, long veins and finally the teeth of a feathered antenna.
  function comb(x, y, length, scale, angle, opacity = 1) {
    beginTransform(x, y, scale, angle, opacity);
    const h = length / scale;
    const count = clamp(floor(h / 26), 4, 13);
    const step = min(22, h / (count + 2));
    const fade =
        linear(0, -24, 0, h + 55, [0, alpha(green, 0)], [0.18, green], [0.84, warm], [1, alpha(warm, 0)]);
    for (const i of [-1, 1]) {
      beginTransform(0, 0, 1, 0, 1, i);
      rule(2, -24, 2, h + 55, fade, 0.86);
      rule(6, -80, 6, h + 19, alpha(warm, 0.52), 0.55);
      for (let n = 0; n < count; n++) {
        const t = n / (count - 1), w = 9 + 25 * sin(PI * (0.03 + 0.86 * t));
        const v = n * step + 12, e = v + w * 0.85;
        const k = n === 1 || n === count - 3 ? gold : n % 4 === 2 ? green : n % 3 === 0 ? mist : pearl;
        trace([[3, v - 8], [w + 7, e - 8], [w + 7, e + step * 1.85]], alpha(line, 0.72), 0.58);
        pane([[3, v], [w, e - 3], [w, e + step * 0.6], [3, v + step * 0.62]], alpha(k, 0.65), line, 0.82);
        pane(
            [[w, e - 3], [w + 4, e - 7], [w + 4, e + step * 0.46], [w, e + step * 0.6]],
            alpha(n % 2 ? moss : straw, 0.64), line, 0.6);
        for (let j = 1; j < 4; j++) {
          rule(3, v + j * 2, w, e - 3 + j * 2, alpha(warm, 0.56), 0.48);
        }
        if (n % 3 === 2) {
          rule(w + 9, e - 18, w + 9, e + 42, alpha(ink, 0.52), 0.55);
          square(w + 7, e - 12, 4, 7, n === 2 ? gold : green, line, 0.46);
        }
      }
      endTransform();
    }
    pane([[0, h + 21], [-5, h - 3], [0, h - 19], [5, h - 3]], straw, warm);
    pane([[0, h + 21], [0, h - 19], [5, h - 3]], green, ink, 0.5);
    rule(0, h + 21, 0, h + 56, gold, 0.65);
    disc(0, h + 56, 1.7, rust);
    endTransform();
  }

  // Rays through a section of a compound objective. Distances run backwards
  // from the focal point so the same assembly can be suspended on any axis.
  function objective(x, y, s, angle) {
    beginTransform(x, y, s, angle);
    rule(-830, 0, 72, 0, alpha(warm, 0.7), 0.64);
    for (const sign of [-1, 1]) {
      beginTransform(0, 0);
      context.scale(1, sign);
      for (let j = 0; j < 6; j++) {
        const o = 51 + j * 7.3;
        trace(
            [
              [-770, o + 125 + j * 11], [-511, o + 125 + j * 11], [-386, o], [-204, o], [-140, o - 22],
              [-47, 5 + j]
            ],
            alpha(j % 2 ? warm : green, 0.34), 0.6);
      }
      const mount = [
        [-428, 81], [-387, 81], [-387, 71], [-375, 71], [-375, 66], [-350, 66], [-350, 56],
        [-309, 56], [-309, 51], [-288, 51], [-288, 57], [-246, 57], [-246, 51], [-234, 51],
        [-234, 45], [-207, 45], [-207, 38], [-165, 38], [-165, 54], [-190, 54], [-190, 61],
        [-218, 61], [-218, 67], [-239, 67], [-239, 77], [-285, 77], [-285, 70], [-310, 70],
        [-310, 77], [-326, 77], [-326, 83], [-385, 83], [-385, 93], [-428, 93]
      ];
      pane(mount, paper, ink, 0.96);
      context.save();
      context.clip(path(mount));
      for (let i = -464; i < -131; i += 3.8) {
        rule(i, 37, i - 60, 99, alpha(ink, 0.55), 0.66);
      }
      context.restore();
      for (const [a, b, w, h, k] of [
               [-443, 78, 38, 7, moss], [-410, 89, 44, 6, straw], [-364, 67, 17, 14, green],
               [-338, 62, 47, 5, straw], [-316, 51, 9, 21, paper], [-269, 57, 13, 16, gold],
               [-247, 59, 39, 4, green], [-201, 44, 42, 6, moss]]) {
        square(a, b, w, h, k, ink, 0.8);
        rule(a, b + 2, a + w, b + 2, pearl, 0.8);
      }
      pane([[-281, 61], [-279, 17], [-276, 17], [-274, 61]], green, ink);
      square(-281, 67, 21, 5, straw, line);
      rule(-473, 97, -236, 97, alpha(warm, 0.76), 0.63);
      for (let j = -426; j < -348; j += 3.4) {
        rule(j, 97, j, 101 + (round((j + 426) / 3.4) % 5 ? 0 : 4), warm, 0.7);
      }
      for (let i = 0; i < 5; i++) {
        const a = -455 - i * 14;
        pane([[a, 81], [a + 20, 81], [a + 33, 67], [a + 33, 58]], i % 2 ? mist : straw, line);
        rule(a, 81, a - 90, 81, alpha(warm, 0.4), 0.84);
      }
      endTransform();
    }
    for (const [x0, h, b, d, k] of [
             [-385, 73, 53, 4, moss], [-350, 65, -3, 31, straw], [-320, 55, 17, -6, green],
             [-256, 56, 22, 18, moss], [-229, 49, -6, 24, straw], [-187, 38, 20, 7, green]]) {
      const glass = linear(
          0, -h, 0, h, [0, alpha(k, 0.82)], [0.35, alpha(pearl, 0.33)], [0.6, alpha(paper, 0.53)],
          [1, alpha(k, 0.75)]);
      drawPath(
          "M" + x0 + " " + (-h) + " Q" + (x0 - b) + " 0 " + x0 + " " + h + " Q" + (x0 + d) + " 0 " + x0 +
              " " + (-h),
          glass, ink, 0.88);
      rule(x0, -h - 24, x0, h + 24, alpha(line, 0.54), 0.46);
    }
    for (let j = -6; j <= 6; j++) {
      const ray = [
        [-745, j * 9.6], [-389, j * 9.6], [-333, j * 6.4], [-278, j * 2.7], [-247, j * 5], [-198, j * 4.8],
        [0, 0]
      ];
      trace(ray, alpha(j === 0 ? rust : abs(j) % 3 ? gold : ink, 0.8), abs(j) % 3 ? 0.59 : 0.88);
    }
    pane([[-185, -25], [0, 0], [-185, 25]], alpha(straw, 0.28), null);
    endTransform();
  }

  // A wing is a sheaf of curved rays. Interval by interval its membrane
  // becomes stepped architectural glass, then dissolves into needle lines.
  function wing(x, y, length, angle, spread, flip = 1, opacity = 1) {
    beginTransform(x, y, length / 540, angle, opacity);
    context.scale(1, flip);
    const count = 21;
    function spot(t, d) {
      const a = spread * (t - 0.46) * (0.58 + d * 0.42);
      const r = (530 - 68 * t + 27 * cos(t * PI * 3)) * d;
      return [r * cos(a), r * sin(a) - sin(d * PI) * (71 - 21 * t)];
    }
    function section(t, u, lo, hi) {
      const pts = [];
      for (let i = 0; i <= 12; i++) {
        pts.push(spot(t, mix(lo, hi, i / 12)));
      }
      for (let i = 12; i >= 0; i--) {
        pts.push(spot(u, mix(lo, hi, i / 12)));
      }
      return pts;
    }
    const fade =
        linear(12, 0, 448, -35, [0, alpha(ink, 0.1)], [0.65, alpha(ink, 0.7)], [1, alpha(line, 0.49)]);
    for (let n = 0; n < count; n++) {
      const t = n / count, u = (n + 1) / count;
      const a = 0.56 - 0.07 * cos(t * 6 * PI) + 0.028 * (n % 3);
      const b = 1 - 0.032 * (n % 4);
      if (n % 4 === 1 || n % 5 === 3) {
        pane(section(t, u, 0.08, b), alpha(n % 2 ? mist : straw, 0.28), null);
      }
      if (n % 3 !== 0) {
        pane(
            section(t + 0.003, u - 0.004, a, b - 0.09),
            alpha([pearl, straw, moss, mist, pearl, green][n % 6], n % 6 === 5 ? 0.42 : 0.58), line, 0.76);
        pane(section(t, u, b - 0.071, b), alpha([green, straw, paper, gold][n % 4], 0.61), ink, 0.89);
        pane(section(t, u, a - 0.09, a - 0.048), n % 3 === 2 ? straw : mist, line, 0.85);
      }
      for (let j = 0; j < (n % 3 === 0 ? 7 : 2); j++) {
        const v = t + j / (count * 9);
        const points = [];
        for (let d = 0; d < 1.17 + 0.12 * sin(11 * t); d += 0.022) {
          points.push(spot(v, d));
        }
        trace(points, j === 0 ? fade : alpha(n % 2 ? warm : green, 0.54), j === 0 ? 1.06 : 0.58);
      }
      if (n % 3 === 1) {
        const [a1, b1] = spot(t, b + 0.066);
        const [a2, b2] = spot(t, b - 0.042);
        rule(a1, b1, a2, b2, ink, 0.95);
        disc(a1, b1, 3.8, straw, ink, 0.82);
        disc(a1, b1, 1.64, ink);
      }
    }
    for (const d of [0.45, 0.467, 0.773, 0.784, 1, 1.016, 1.11]) {
      const points = [];
      for (let t = -0.1; t < 1.08; t += 0.008) {
        points.push(spot(t, d));
      }
      trace(points, alpha(warm, d === 1 ? 0.9 : 0.46), d === 1 ? 1.3 : 0.68);
    }
    endTransform();
  }

  function orbits(x, y, r, from = -PI, to = PI) {
    for (let i = 0; i < 7; i++) {
      const a = from + 0.075 * i, b = to - 0.14 * i;
      if (b > a) {
        arc(x, y, r * (1 + 0.024 * i), a, b, alpha(i === 2 ? gold : line, i % 3 ? 0.45 : 0.76),
            i === 2 ? 1.6 : 0.62);
      }
    }
    for (let n = 0; n <= 200; n++) {
      const t = mix(from, to, n / 200);
      const extent = n % 10 === 0 ? 0.080 : n % 5 === 0 ? 0.043 : 0.017;
      const a = r * 1.07, b = a + extent * r;
      rule(
          x + a * cos(t), y + a * sin(t), x + b * cos(t), y + b * sin(t),
          alpha(n % 5 === 0 ? warm : green, 0.72), 0.7);
    }
  }

  // Refracted bundles. Parallelism is broken only in the glass at the waist.
  function bundle(x1, y1, x2, y2, width, bow, opacity) {
    const d = hypot(x2 - x1, y2 - y1);
    beginTransform(x1, y1, 1, atan2(y2 - y1, x2 - x1), opacity);
    for (let n = -12; n <= 12; n++) {
      const v = n * width / 24;
      const p = new Path2D();
      p.moveTo(0, v * 0.08);
      p.bezierCurveTo(0.22 * d, bow + v * 1.4, 0.31 * d, bow + v, 0.53 * d, bow * 0.38 + v * 0.11);
      p.bezierCurveTo(0.76 * d, -0.39 * bow - v * 0.83, 0.93 * d, -bow * 0.23 - v * 0.34, d, 0);
      drawPath(p, null, n % 6 === 0 ? green : n % 3 === 0 ? gold : warm, n % 6 === 0 ? 0.95 : 0.53);
    }
    endTransform();
  }

  function breath(x, y, s) {
    beginTransform(x, y, s);
    wash(180, 108, 360, 290, straw, 0.31);
    wash(324, 168, 195, 264, mist, 0.43);
    wing(211, 138, 495, -0.16, 1.43, 1, 0.95);
    // Meridian and the upper vanes of the darkroom.
    orbits(162, 122, 188, -3.39, 1.8);
    for (let i = 0; i < 5; i++) {
      const d = i * 5;
      arc(161, 120, 213 + d, -3.67, -0.85, alpha(green, 0.35), 0.6);
      rule(320 + d, -225, 320 + d, 549, alpha(line, 0.54), 0.59);
      rule(329, 5 + d, 790, 5 + d, alpha(warm, 0.39), 0.72);
    }
    comb(342, -168, 390, 0.92, 0, 0.98);
    comb(410, 341, 293, 0.76, PI, 0.87);
    comb(658, 51, 193, 0.8, PI / 2, 0.84);
    objective(-64, 34, 0.97, 0.318);
    for (let i = -3; i <= 3; i++) {
      const dx = i * 5.2;
      trace(
          [[-64 + dx, -266], [-64 + dx, -15 + dx * 0.32], [-64, 34]], alpha(i % 2 ? warm : gold, 0.64), 0.8);
      rule(-54, 34, 13, 76 + dx, alpha(i % 2 ? warm : gold, 0.32), 0.58);
    }
    wash(-3, 67, 48, 29, straw, 0.69);
    dust(-6, 66, 34, 24, 44);
    glint(-5, 66, 8, gold);
    disc(6, 72, 1.45, rust);
    rule(-279, 34, -23, 34, alpha(warm, 0.58), 0.56);
    dust(-49, 31, 110, 93, 154);
    sun(-64, 34, 21);
    plate("breath", 157, 196, 314, 0.90);
    // The axis of the wing runs directly through the eyespot in her hair.
    arc(214, 141, 33, -1.28, 1.33, alpha(straw, 0.88), 0.68);
    arc(214, 141, 39, -1.18, 1.35, alpha(gold, 0.95), 0.89);
    for (let i = -2; i <= 2; i++) {
      const u = i * 8;
      trace(
          [[253, 141 + u], [309 + u, 141 + u], [410 + u, 242 + u], [410 + u, 510]],
          alpha(i % 2 ? warm : green, 0.75), 0.7);
    }
    endTransform();
  }

  function descent(x, y, s) {
    beginTransform(x, y, s);
    wash(0, 149, 371, 201, straw, 0.43);
    orbits(0, 166, 123, -PI * 1.23, 0.33);
    orbits(0, 164, 101, 0.15, PI - 0.15);
    for (const sign of [-1, 1]) {
      beginTransform(0, 0, 1, 0, 1, sign);
      for (let i = 0; i < 5; i++) {
        const d = i * 4;
        trace(
            [[77 + d, -192], [77 + d, 24], [165 + d, 99 + d], [377 + d * 4, 99 + d]], alpha(green, 0.64),
            0.7);
        trace([[0, 268 + d], [155, 268 + d], [234 + d, 189], [234 + d, 110]], alpha(warm, 0.69), 0.65);
      }
      for (let i = 0; i < 8; i++) {
        const a = i * 13 + 86;
        const k = [mist, straw, green, paper][i % 4];
        const b = 57 + 12 * cos(i * 0.64);
        const h = i % 3 === 1 ? 52 : 34;
        rule(a, -299, a, 182, alpha(ink, 0.55), 0.66);
        pane([[a, -60], [a + 9, -60], [a + 9, b], [a, b + 13]], alpha(k, 0.43), line, 0.68);
        pane([[a, b + 17], [a + 9, b + 4], [a + 9, b + h], [a, b + h + 11]], alpha(k, 0.72), line, 0.7);
      }
      comb(61, -61, 195, 0.84, 0, 0.89);
      comb(301, -146, 231, 0.66, 0, 0.94);
      for (let i = 0; i < 7; i++) {
        const d = i * 4.5;
        trace(
            [[321 + d, -47], [321 + d, 126 + d], [261, 186], [261, 334]], alpha(i === 4 ? gold : ink, 0.55),
            0.72);
      }
      rule(0, 252, 498, 252, linear(0, 0, 498, 0, [0, alpha(warm, 0.76)], [1, alpha(warm, 0)]), 0.72);
      disc(261, 208, 10, pearl, line, 0.7);
      disc(261, 208, 7, green, ink);
      glint(261, 208, 4, pearl);
      dust(251, 218, 58, 33, 49);
      endTransform();
    }
    for (const sign of [-1, 1]) {
      beginTransform(0, 0, 1, 0, 1, sign);
      for (let j = 0; j < 14; j++) {
        const t = j / 14;
        const k = [mist, pearl, straw, moss, pearl][j % 5];
        const a = 85 * t, b = 85 * (t + 1 / 14);
        const u = 22 * t + 6 * t * t, v = 22 * (t + 1 / 14) + 6 * (t + 1 / 14) ** 2;
        pane(
            [[a, 2], [b, 2], [v, -95], [v, -145 - 66 * t], [u, -144 - 66 * t], [u, -94]], alpha(k, 0.8), line,
            0.67);
        rule(a, -1, u, -125, alpha(warm, 0.59), 0.61);
      }
      endTransform();
    }
    // The supplied plate is upright. Give it a half-turn in the drawing.
    plate("descent", 0, 114.55, 550, 0.95, PI);
    // A retaining band continues the pleats into the suspended mount.
    for (const sign of [-1, 1]) {
      beginTransform(0, 0, 1, 0, 1, sign);
      square(0, -4, 88, 7, straw, ink, 0.86);
      rule(0, -2, 89, -2, pearl, 1.35);
      for (let j = 0; j < 12; j++) {
        const px = j * 7.2;
        pane([[px - 3, 0], [px, -3], [px + 3, 0], [px, 3]], j % 3 === 0 ? green : pearl, warm, 0.59);
        if (j % 3 === 1) {
          rule(px, -18, px, 10, alpha(ink, 0.55), 0.71);
        }
      }
      endTransform();
    }
    dust(0, 251, 84, 46, 87);
    sun(0, 260, 14);
    endTransform();
  }

  function imago(x, y, s, angle) {
    beginTransform(x, y, s, angle);
    wash(0, 0, 379, 145, mist, 0.56);
    orbits(0, -6, 161);
    for (const side of [-1, 1]) {
      beginTransform(0, 0, 1, 0, 1, side);
      wing(26, -1, 371, 0.11, 0.73, 1, 0.8);
      comb(210, -32, 276, 0.85, -PI / 2, 0.92);
      for (let i = 0; i < 7; i++) {
        const d = i * 3;
        trace(
            [[0, d - 35], [347, d - 35], [391, d + 9], [1090, d + 9]],
            alpha(i % 2 === 0 ? green : gold, 0.46), 0.74);
      }
      rule(288, -162, 288, 96, alpha(line, 0.64), 0.82);
      dust(231, -1, 139, 92, 76);
      endTransform();
    }
    plate("imago", 0, 0, 404, 0.94);
    endTransform();
  }

  function witness(x, y, s) {
    beginTransform(x, y, s);
    wash(0, 0, 273, 102, straw, 0.42);
    orbits(0, 0, 65);
    for (const side of [-1, 1]) {
      beginTransform(0, 0, 1, 0, 1, side);
      for (let i = 0; i < 14; i++) {
        const h = (i - 6) * 3;
        const p = new Path2D();
        p.moveTo(46, h * 2);
        p.quadraticCurveTo(127, 10, 165, h * 0.65);
        p.bezierCurveTo(264, -17 + h, 350, -4 + h * 0.25, 764, 0);
        drawPath(p, null, alpha(i % 4 ? line : gold, 0.72), 0.6);
      }
      comb(136, 3, 200, 0.58, -PI / 2, 0.91);
      sun(371, 2, 7, false);
      dust(100, 0, 128, 63, 59);
      for (let i = 0; i < 7; i++) {
        const u = i * 7;
        trace([[18 + u, -458], [18 + u, -98], [94 + u, -22], [128 + u, -22]], alpha(warm, 0.56));
      }
      endTransform();
    }
    plate("witness", 0, 0, 262, 0.92);
    endTransform();
  }

  function eclipse(x, y, r) {
    beginTransform(x, y, r / eclipseRadius);
    wash(0, 0, 416, 423, mist, 0.54);
    orbits(0, 0, 175);
    disc(0, 0, 164, pearl, ink);
    for (let n = 0; n < 72; n++) {
      beginTransform(0, 0, 1, n * tau / 72);
      const v = n % 6;
      const k = [gold, straw, pearl, moss, green, mist][v];
      pane([[3, -91], [5, -126], [0, -160], [-5, -126], [-3, -91]], alpha(k, 0.73), ink, 0.65);
      rule(0, -158, 0, -103, warm, 0.6);
      trace([[0, -162], [0, -199], [9, -208], [9, v === 1 ? -250 : -213]], alpha(green, 0.68), 0.85);
      if (v === 1) {
        disc(9, -249, 2.4, gold, ink);
      }
      endTransform();
    }
    disc(0, 0, 116, green, ink);
    for (let i = 0; i < 12; i++) {
      beginTransform(0, 0, 1, i * tau / 12);
      drawPath("M0 -115 Q75 -93 83 11 L68 39 Q55 -74 0 -115", i % 3 === 0 ? straw : mist, ink, 1);
      disc(25, -96, 4, green, ink);
      rule(22, -97, 28, -95, pearl);
      endTransform();
    }
    disc(0, 0, 81, ink, warm);
    arc(0, 0, 84, 0, tau, gold, 2);
    // One uninterrupted line thickens into crescents within the pupil.
    for (let j = 0; j < 1250; j++) {
      const a = j * 0.115, r = 4 + j * 0.059;
      const u = a + 0.119, d = r + 0.063;
      rule(
          r * cos(a), r * sin(a), d * cos(u), d * sin(u), alpha(straw, 0.64),
          0.38 + 1.79 * (0.5 + 0.5 * cos(a - r * 0.055)) ** 2);
    }
    dust(0, 0, 71, 68, 85);
    plate("sleep", 0, 0, sleepWidth, 1);
    glint(-63, -46, 10, pearl);
    disc(0, 0, 72, null, straw, 0.55);
    endTransform();
  }

  function margins(start, bottom) {
    const scale = clamp(contentLeft / 78, 0.42, 1.24);
    for (const sign of [-1, 1]) {
      const a = sign === 1 ? contentLeft * 0.37 : pageWidth - contentLeft * 0.37;
      beginTransform(a, start, scale, 0, sign === 1 ? 0.71 : 0.92, sign);
      const h = (bottom - start) / scale;
      for (const d of [-17, -11, -7, 7, 11, 17]) {
        const k = linear(
            0, 0, 0, h, [0, alpha(warm, 0)], [0.12, alpha(warm, 0.68)], [0.6, alpha(ink, 0.4)],
            [1, alpha(line, 0)]);
        rule(d, 0, d, h, k, 0.81);
      }
      for (let y = sign === 1 ? 222 : 91, i = 0; y < h - 50; y += i % 2 ? 978 : 789, i++) {
        const extent = min(372, h - y);
        if (extent < 96) {
          break;
        }
        const s = i % 2 ? 1 : -1;
        comb(0, s === 1 ? y : y + extent, extent, 1, s === 1 ? 0 : PI, 0.94);
        if (s === 1) {
          sun(0, y - 68, 9, false);
        }
      }
      endTransform();
    }
  }

  function landing() {
    const photo = box(".comparison"), modules = box(".landing-modules");
    const stages = box(".chain-card"), stocks = box(".stock-pictures");
    const releases = box(".release-cards"), foot = box(".site-foot");
    const {columns, ceiling, cx, cy, er, dx, dy, descentSize, mx, my, mothSize, ex, ey, eyeSize} =
        homeGeometry(layout);
    let size, x, y;
    if (columns) {
      const right = endOfText("h1");
      size = clamp((modules.x - right) / 358, 0.55, 1.08);
      x = modules.x - 264 * size;
      y = max(box(".site-head").b + 6, box("h1").y - 99 * size);
    } else if (pageWidth > 535) {
      size = clamp((pageWidth - endOfText("h1") - contentLeft) / 379, 0.39, 0.99);
      x = contentRight - 269 * size;
      y = box(".site-head").b + 6;
    } else {
      size = clamp((contentRight - endOfText(".kicker")) / 344, 0.305, 0.435);
      x = contentRight - 288 * size;
      y = box(".site-head").b + 6;
    }
    margins(22, foot.y);
    bundle(x + 210 * size, y + 142 * size, cx, cy, er * 0.78, -min(pageWidth, 1680) * 0.09, 0.62);
    bundle(cx, cy, dx, dy + 153 * descentSize, er * 1.22, pageWidth * 0.12, 0.7);
    bundle(cx, cy, -92, photo.y + 104, 106, 76, 0.56);
    bundle(
        dx, dy + 260 * descentSize, mx, my, min(180, pageWidth * 0.22), -pageWidth * 0.18,
        small ? 0.38 : 0.66);
    bundle(mx, my, ex, ey, min(221, pageWidth * 0.22), pageWidth * 0.23, small ? 0.41 : 0.66);
    wing(cx, cy, min(pageWidth * 0.57, er * 3.18), -2.62, 1.28, -1, 0.52);
    wing(cx, cy, min(pageWidth * 0.54, er * 2.7), 0.24, 1.12, 1, 0.57);
    if (columns) {
      comb(modules.x - 12, photo.y + 38, 401, 0.64, 0, 0.8);
      comb(modules.x - 12, ceiling - 12, 288, 0.68, PI, 0.75);
    }
    eclipse(cx, cy, er);
    breath(x, y, size);
    const hx = contentLeft + (contentRight - contentLeft) * 0.42, hy = stages.y + stages.h * 0.52;
    objective(hx, hy, min(0.84, pageWidth / 1440), PI + 0.12);
    orbits(hx, hy, min(pageWidth * 0.19, 163));
    sun(hx, hy, 32);
    bundle(hx, hy, dx, dy + 260 * descentSize, 120, 67, 0.62);
    bundle(hx, hy, mx, my, 128, 124, 0.63);
    descent(dx, dy, descentSize);
    const axis = stocks.y + stocks.h * 0.55;
    const depth = ey - stocks.y;
    wing(ex, ey, min(pageWidth * 0.66, depth * 1.14), -2.17, 1.14, 1, 0.7);
    wing(ex, ey, min(pageWidth * 0.59, depth * 1.08), -0.97, 1.14, -1, 0.68);
    const moonX = pageWidth * 0.34, moonR = min(149, pageWidth * 0.16);
    orbits(moonX, axis, moonR, -0.5, 5);
    rule(moonX, axis - moonR * 1.3, moonX, axis + moonR * 1.3, alpha(green, 0.42));
    sun(moonX, axis, moonR * 0.28);
    dust(moonX, axis, moonR * 0.81, moonR * 0.81, 81);
    imago(mx, my, mothSize, columns ? -0.153 : -0.1);
    const endY = foot.y - (small ? 22 : 14);
    for (const s of [-1, 1]) {
      const width = min(1, (contentRight - contentLeft) / 930);
      for (let i = 0; i < 8; i++) {
        const px = ex + s * (65 + i * 11) * width;
        const t = ey + 100 - i * 5;
        const k = i === 0 || i === 7 ? green : i % 2 ? gold : warm;
        trace(
            [[ex, ey], [px, t], [px, endY - 120 - i * 8], [ex + s * (12 + i * 2), endY - 68 - i * 7]],
            alpha(k, 0.65), 0.74);
      }
      comb(ex + s * 41 * width, releases.y + 28, max(111, endY - releases.y - 101), 0.58 * width, 0, 0.86);
    }
    witness(ex, ey, eyeSize);
    sun(ex, endY - 44, 10);
    dust(ex, endY - 43, 103, 34, 73);
  }

  function inside() {
    const foot = box(".site-foot");
    const sheet = layout.sheet;
    const y = box("main").y;
    const narrow = pageWidth <= 640;
    const s = clamp((contentRight - contentLeft) / 1300, 0.3, 1);
    const x = narrow ? contentRight - 62 : contentLeft + (contentRight - contentLeft) * 0.745;
    const clear = box(".site-head").b + 11;
    margins(y - 50, foot.y);
    if (sheet) {
      objective(pageWidth * 0.54, 18, max(0.42, s * 0.6), 0.21);
      sun(pageWidth * 0.54, 18, 11);
      wing(pageWidth * 0.54, 18, pageWidth * 0.52, -0.1, 0.78, -1, 0.75);
    } else if (layout.manual) {
      const z = narrow ? 0.37 : s;
      bundle(x + 105 * z, y + z * 94, contentLeft + 49, foot.y, 100, -77, 0.57);
      eclipse(contentLeft + (contentRight - contentLeft) * 0.4, foot.y - 148, 110 * z);
      breath(x - 99 * z, clear, z);
    } else if (layout.stocks) {
      const mid = narrow ? x : pageWidth <= 920 ? contentRight - 151 * s : pageWidth * 0.55;
      const z = narrow ? 0.32 : s * 0.83;
      const top = max(y + z * 95, clear + z * 102);
      bundle(mid, top, 0, foot.y, 182, 156, 0.62);
      imago(mid, top, z, -0.18);
    } else if (layout.releases) {
      const z = narrow ? 0.255 : min(s * 0.94, (contentRight - endOfText("h1") - 12) / 542);
      const mid = narrow ? x : contentRight - 295 * z;
      const top = clear - 12 * z;
      bundle(mid, top + 260 * z, pageWidth * 0.53, foot.y, 177, 154, 0.54);
      descent(mid, top, z);
    } else {
      const z = narrow ? 0.43 : s;
      wing(x, y + 65 * z, 452 * z, -0.17, 1.32, -1, 0.69);
      witness(x, y + 65 * z, z);
      objective(x - 131 * z, y + 65 * z, z * 0.56, 0.25);
    }
    if (!sheet) {
      comb(pageWidth * 0.55, foot.y - 264, 208, s * 0.76, 0, 0.88);
    }
  }

  // A lost 2D context can silently drop draws. Check after the last use,
  // before resizing a temporary surface or handing off the finished frame.
  function checkContext(ctx) {
    if (ctx.isContextLost?.()) throw new Error("Page illustration lost its drawing context.");
  }

  // Text clearance follows the actual glyph lines even if a fallback font wraps.
  // Photographs and card interiors should read like solid sheets of paper.
  function reserve() {
    const scale = min(0.65, 6200 / pageHeight);
    const mask = surface();
    mask.width = Math.ceil(pageWidth * scale);
    mask.height = Math.ceil(pageHeight * scale);
    const g = mask.getContext("2d", raster);
    g.scale(scale, scale);
    const protect = (x, y, w, h, r = 0) => {
      g.beginPath();
      g.roundRect(x, y, w, h, r);
      g.fill();
    };
    context.save();
    context.globalCompositeOperation = "destination-out";
    // These are alpha masks at 0.65 scale or smaller. Use the cheaper
    // enlargement here only. restore() keeps plates and grain at high.
    if (separate) context.imageSmoothingQuality = "medium";
    for (const {x, y, w, h, fade} of layout.blocks) {
      if (fade) {
        g.fillStyle = linear(0, y - 54, 0, y, [0, "#0000"], [1, "#000"]);
        g.fillRect(x - 9, y - 54, w + 18, h + 64);
        g.fillStyle = "#000";
      } else {
        protect(x + 1, y + 1, w - 2, h - 2, 10);
      }
    }
    context.drawImage(mask, 0, 0, pageWidth, pageHeight);
    g.clearRect(0, 0, pageWidth, pageHeight);
    for (const rect of layout.clear) protect(...rect);
    if (home && pageWidth < 1390) {
      // When the introduction wraps across her shoulder, let the engraving
      // dissolve into the page in one piece instead of leaving a cut-out.
      const lead = box(".lede"), headline = box("h1"), ruler = box(".ruler");
      const start = pageWidth < 536 ? headline.y - 7 : lead.y - 1;
      const rightEdge = box(".comparison").r;
      if (pageWidth < 536 ||
          (endOfText(".lede") > rightEdge - 193 &&
           endOfText(".lede") > rightEdge - 273 * min(1, (rightEdge - endOfText("h1") + 24) / 358))) {
        protect(contentLeft, start, rightEdge - contentLeft + 9, ruler.b - start, 9);
      }
    }
    const blur = surface();
    blur.width = mask.width;
    blur.height = mask.height;
    const soft = blur.getContext("2d", raster);
    for (const [radius, amount] of [[small ? 17 : 47, 0.78], [small ? 7 : 19, 0.96], [small ? 2 : 6, 0.96]]) {
      soft.filter = "blur(" + (radius * scale) + "px)";
      soft.globalAlpha = amount;
      soft.drawImage(mask, 0, 0);
    }
    context.drawImage(blur, 0, 0, pageWidth, pageHeight);
    context.restore();
    checkContext(g);
    checkContext(soft);
  }

  function grain() {
    const tile = surface();
    tile.width = tile.height = 193;
    const ctx = tile.getContext("2d");
    const data = ctx.createImageData(193, 193);
    for (let i = 0; i < data.data.length; i += 4) {
      const v = random() > 0.45 ? 255 : 37;
      data.data.set([v, v, v - 6, floor(8 * random())], i);
    }
    ctx.putImageData(data, 0, 0);
    square(0, 0, pageWidth, pageHeight, context.createPattern(tile, "repeat"));
    checkContext(ctx);
  }

  // Cropping drawImage's source rectangle can still upload the whole
  // surface in one GPU task. Bound each source to four megapixels. Copy
  // replaces transparent pixels too, so no earlier strip can show through.
  function upload(layer) {
    const rows = floor(4 * 1024 * 1024 / layer.width);
    if (rows >= layer.height) {
      context.drawImage(layer, 0, 0);
      return;
    }
    const strip = new OffscreenCanvas(layer.width, rows);
    const buffer = strip.getContext("2d", raster);
    buffer.globalCompositeOperation = "copy";
    try {
      for (let y = 0; y < layer.height; y += rows) {
        buffer.drawImage(layer, 0, -y);
        context.drawImage(strip, 0, y);
      }
      checkContext(buffer);
    } finally {
      strip.width = 0;
    }
  }

  // Keep the original sampling density, scaling and deterministic grain.
  const density = min(max(1.65, layout.density), 2, sqrt(24000000 / (pageWidth * pageHeight)),
                      15200 / pageHeight, 15200 / pageWidth);
  canvas.width = round(pageWidth * density);
  canvas.height = round(pageHeight * density);
  const layer = separate ? new OffscreenCanvas(canvas.width, canvas.height) : canvas;
  function prepare(ctx) {
    ctx.scale(canvas.width / pageWidth, canvas.height / pageHeight);
    ctx.lineJoin = "round";
    ctx.imageSmoothingQuality = "high";
  }
  let context = layer.getContext("2d", raster);
  prepare(context);
  if (home) {
    landing();
  } else {
    inside();
  }
  if (separate) {
    const linework = context;
    context = canvas.getContext("2d");
    try {
      upload(layer);
      checkContext(linework);
    } finally {
      // The worker can sit idle for a long time before garbage collection.
      layer.width = 0;
    }
    prepare(context);
  }
  reserve();
  grain();
  // Returning to the heading before Breath arrives should still show plain paper.
  if ((home || layout.manual) && !plates.breath) {
    context.clearRect(0, 0, pageWidth, home ? box(".comparison").y : box(".manual-index").y);
  }
  checkContext(context);
}
