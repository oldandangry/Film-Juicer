// The Secret History of Light. Capture layout once on the page. Draw a complete
// frame off the UI thread, including the masks that keep type and controls clear.
"use strict";

const sleepWidth = 137, eclipseRadius = 185;

// The size of each master in pixels and its stored reductions. A canvas
// averages a plate down in halves before it samples. A reduction draws the
// same pixels as the master where it is itself drawn at half size or less.
const masters = {
  breath: {width: 1122, height: 1402, reductions: [2]},
  chamber: {width: 1254, height: 1254, reductions: [2, 4]},
  descent: {width: 1942, height: 809, reductions: [2, 4]},
  imago: {width: 1774, height: 887, reductions: [2, 4]},
  owl: {width: 1171, height: 1343, reductions: []},
  sleep: {width: 1254, height: 1254, reductions: [2, 4]},
};

(() => {
  if (typeof document === "undefined") {
    const plates = {};
    const surface = new OffscreenCanvas(1, 1);
    let layout, masks;
    self.onmessage = ({data}) => {
      // Home sends a new layout ahead of its plates. The masks need only
      // the layout, so they can be ready when the first plate arrives.
      if (data.layout) {
        layout = data.layout;
        masks = layout.home ? clearance(layout, {willReadFrequently: true}) : null;
      }
      if (!data.images) return;
      for (const [name, image] of Object.entries(data.images)) {
        plates[name]?.close();
        plates[name] = image;
      }
      drawPage(surface, layout, plates, masks);
      const frame = surface.transferToImageBitmap();
      self.postMessage(frame, [frame]);
    };
    return;
  }

  const $ = (selector) => document.querySelector(selector);
  const script = new URL(document.currentScript.src);
  const {min, max} = Math;
  const screenPaper = matchMedia("screen and (forced-colors: none)");
  const page = $(".page");
  const home = !!$(".landing-hero");
  const manual = !!$(".manual-index");
  const chapter = !!$(".chapter-head-inner");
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
    if (manual || chapter) {
      anchors.push(".chapter-lede");
      if (manual) anchors.push(".manual-index");
      else anchors.push("h1", ".chapter-layout");
      for (const q of ["h1", ".kicker", ".chapter-lede"]) ends[q] = endOfText(q);
    }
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
    return {width, height, density: devicePixelRatio, home, manual, chapter, stocks, releases, sheet, boxes, ends, blocks, clear};
  }

  const canvas = document.createElement("canvas");
  canvas.hidden = true;
  canvas.className = "illustration";
  canvas.setAttribute("aria-hidden", "true");
  const plates = {};
  const names = home ? ["breath", "sleep", "descent", "imago", "chamber"] : manual ? ["owl", "sleep"] :
      stocks ? ["imago"] : releases ? ["descent"] : sheet ? [] : ["chamber"];
  // The reduction last requested and last decoded for each plate.
  const requested = {}, decoded = {};
  const remaining = new Set(), nearby = new Set();
  let worker, pending = {}, stopped = false, loading = 0;
  let layout, posted, drawing, displayed, regions, canRedraw = sheet;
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
        // A covered plate waits until a resize uncovers it. A larger
        // drawing or a denser screen can need a finer copy.
        remaining.clear();
        nearby.clear();
        for (const name of names) {
          if (!regions[name]?.covered && !(requested[name] <= reduction(name))) remaining.add(name);
        }
        if (home && worker) worker.postMessage({layout: posted = layout});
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
      if (area.top < bottom && area.bottom > top) {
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
        if (area && area.top < bottom + margin && area.bottom > top - margin) nearby.add(name);
        if (wanted(name) || (!loading && area.entered != null)) request(name, "auto");
      }
      if (!loading && nearby.size) request(nearby.values().next().value);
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
        const change = layout === posted ? null : posted = layout;
        worker.postMessage({layout: change, images: pending}, Object.values(pending));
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

  // The smallest stored copy that draws the same pixels at this size.
  function reduction(name) {
    const {width, reductions} = masters[name];
    // Reading the page width can force a layout ahead of the first request.
    if (!reductions.length) return 1;
    const density = min(max(1.65, devicePixelRatio), 2);
    const scale = plateWidth(name, document.documentElement.clientWidth, layout) * density / width;
    return reductions.findLast((n) => scale * n <= 0.5) ?? 1;
  }

  async function request(name, priority = "low") {
    remaining.delete(name);
    nearby.delete(name);
    loading++;
    const size = requested[name] = reduction(name);
    const image = new Image();
    image.fetchPriority = priority;
    image.src = new URL(`../plates/${name}${size > 1 ? "-" + size : ""}.webp${script.search}`, script);
    try {
      await image.decode();
      if (stopped) return;
      const plate = worker ? await createImageBitmap(image) : image;
      // After a resize the finer copy can arrive before the coarser one.
      if (stopped || decoded[name] < size) {
        if (worker) plate.close();
        return;
      }
      if (worker) pending[name]?.close();
      decoded[name] = size;
      pending[name] = plate;
      pendingSince ??= performance.now();
    } catch (error) {
      console.warn("Could not load illustration plate " + name, error);
      if (!home && !manual && !decoded[name]) stop();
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
    if (names.length) request(names[0]);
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

// The width of a plate on the page in CSS pixels. The first request does
// not wait for type, so estimate from the window until the text is measured.
function plateWidth(name, pageWidth, layout) {
  const {min, max} = Math;
  if (layout?.home) {
    const {breathSize, er, descentSize, mothSize, eyeRadius} = homeGeometry(layout);
    return {
      breath: 314 * breathSize,
      sleep: er / eclipseRadius * sleepWidth,
      descent: 550 * descentSize,
      imago: 404 * mothSize,
      chamber: 2 * eyeRadius,
    }[name];
  }
  if (layout?.chapter) return 2 * chapterEye(layout).radius;
  const narrow = pageWidth <= 640, span = min(1, pageWidth / 1300);
  return {
    breath: 314 * (pageWidth > 535 ? 1.08 : 0.435),
    sleep: 110 * max(0.37, span) / eclipseRadius * sleepWidth,
    descent: 550 * (narrow ? 0.255 : 0.94 * span),
    imago: 404 * (narrow ? 0.32 : 0.83 * span),
    chamber: 2 * (narrow ? 50 : 82),
  }[name];
}

function plateRegions(layout) {
  const box = (selector) => layout.boxes[selector];
  // The sleeper is a disc. Behind one opaque card or photograph, with room
  // for its soft edge, the mask removes every pixel of the plate.
  const sleeper = (x, y, radius) => {
    const half = radius / eclipseRadius * sleepWidth / 2, inset = half + 12;
    const covered = layout.blocks.some((b) => !b.fade && x - inset > b.x && x + inset < b.r &&
                                              y - inset > b.y && y + inset < b.b);
    return {top: y - half, bottom: y + half, covered};
  };
  if (layout.manual) {
    const {x, y, radius} = manualEclipse(layout);
    return {owl: {top: 0, bottom: box(".manual-index").y}, sleep: sleeper(x, y, radius)};
  }
  if (!layout.home) return {};
  const photo = box(".comparison");
  const {cx, cy, er, dy, descentSize, my, mothSize, ey, eyeRadius} = homeGeometry(layout);
  // Conservative vertical bounds in drawing units. Imago is 404 × 202
  // and tilts by up to 0.153 radians. The Chamber is a square plate.
  return {
    breath: {top: 0, bottom: photo.y},
    sleep: sleeper(cx, cy, er),
    descent: {top: dy - 1, bottom: dy + 230 * descentSize},
    imago: {top: my - 132 * mothSize, bottom: my + 132 * mothSize},
    chamber: {top: ey - eyeRadius, bottom: ey + eyeRadius},
  };
}

// Choose the largest inscribed dial beside the introduction, title or
// chapter label, keeping the chapter's original line breaks.
function chapterEye({width, boxes, ends}) {
  const {min, max} = Math;
  const contentRight = width - boxes[".site-head"].x, top = boxes[".site-head"].b + 3;
  const title = ends.h1, label = ends[".kicker"];
  const eye = {radius: 0};
  for (const [text, bottom] of [
    [max(title, ends[".chapter-lede"]), boxes[".chapter-layout"].y - 36],
    [title, boxes[".chapter-lede"].y - 15],
    [label, boxes.h1.y - 5],
  ]) {
    const start = max(text, label) + (width <= 640 ? 12 : 24);
    const radius = min(82, (contentRight - start - 4) / 2.7, (bottom - top) / 2.72);
    if (radius > eye.radius) Object.assign(eye, {radius, start, eyeY: (top + bottom) * 0.5});
  }
  return eye;
}

function manualEclipse(layout) {
  const left = layout.boxes[".site-head"].x, span = layout.width - 2 * left;
  return {x: left + span * 0.4, y: layout.boxes[".site-foot"].y - 148,
          radius: 110 * Math.min(1, Math.max(0.37, span / 1300))};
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
  const clamp = (x, a, b) => min(b, max(a, x));
  const head = box(".site-head").b + 6;
  const breathSize = columns ? clamp((modules.x - endOfText("h1")) / 358, 0.55, 1.08) :
      pageWidth > 535        ? clamp((pageWidth - endOfText("h1") - contentLeft) / 379, 0.39, 0.99) :
                               clamp((contentRight - endOfText(".kicker")) / 344, 0.305, 0.435);
  const breathX = columns ? modules.x - 264 * breathSize :
      pageWidth > 535     ? contentRight - 269 * breathSize :
                            contentRight - 288 * breathSize;
  const breathY = columns ? max(head, box("h1").y - 99 * breathSize) : head;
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
  // The cutaway and its two flanking lenses scale independently. When
  // the title fills its row the eye sits in the clear band above it.
  const titleEnd = endOfText("#notes-title");
  const spaceRight = contentRight - titleEnd, gap = releases.y - stocks.b;
  const stacked = spaceRight < 102;
  const lensScale = max(0.18, min(1.12, (gap - 8) / 107, spaceRight / 284));
  const eyeRadius = stacked ? min(25, gap * 0.19) : min(gap * 0.365, (spaceRight - 13) / 2.68);
  const rim = eyeRadius * 1.34;
  const ex = stacked ? contentRight - 50 :
      pageWidth < 735 ? max(titleEnd + rim + 12, contentRight - max(rim + 2, 137 * lensScale)) :
                        max(contentLeft + (contentRight - contentLeft) * 0.546, titleEnd + rim + 15);
  const ey = stocks.b + (stacked ? 36 : gap * 0.5);
  return {columns, ceiling, breathX, breathY, breathSize, cx, cy, er, dx, dy, descentSize, mx, my, mothSize, ex, ey, lensScale, eyeRadius};
}

// Text clearance follows the actual glyph lines even if a fallback font wraps.
// Photographs and card interiors should read like solid sheets of paper.
// Both are alpha masks at 0.65 of a CSS pixel or smaller.
function clearance(layout, raster) {
  const {min, ceil} = Math;
  const {width, height, home, boxes, ends} = layout;
  const small = width < 641, scale = min(0.65, 6200 / height);
  const surface = () => {
    const mask = typeof document === "undefined" ? new OffscreenCanvas(1, 1) : document.createElement("canvas");
    mask.width = ceil(width * scale);
    mask.height = ceil(height * scale);
    return mask.getContext("2d", raster);
  };
  const protect = (g, x, y, w, h, r = 0) => {
    g.beginPath();
    g.roundRect(x, y, w, h, r);
    g.fill();
  };
  const cards = surface();
  cards.scale(scale, scale);
  for (const {x, y, w, h, fade} of layout.blocks) {
    if (fade) {
      const edge = cards.createLinearGradient(0, y - 54, 0, y);
      edge.addColorStop(0, "#0000");
      edge.addColorStop(1, "#000");
      cards.fillStyle = edge;
      cards.fillRect(x - 9, y - 54, w + 18, h + 64);
      cards.fillStyle = "#000";
    } else {
      protect(cards, x + 1, y + 1, w - 2, h - 2, 10);
    }
  }
  const type = surface();
  type.scale(scale, scale);
  for (const rect of layout.clear) protect(type, ...rect);
  if (home && width < 1390) {
    // When the introduction wraps across her shoulder, let the engraving
    // dissolve into the page in one piece instead of leaving a cut-out.
    const left = boxes[".site-head"].x;
    const lead = boxes[".lede"], headline = boxes.h1, ruler = boxes[".ruler"];
    const start = width < 536 ? headline.y - 7 : lead.y - 1;
    const rightEdge = boxes[".comparison"].r;
    if (width < 536 ||
        (ends[".lede"] > rightEdge - 193 &&
         ends[".lede"] > rightEdge - 273 * min(1, (rightEdge - ends.h1 + 24) / 358))) {
      protect(type, left, start, rightEdge - left + 9, ruler.b - start, 9);
    }
  }
  const soft = surface();
  for (const [radius, amount] of [[small ? 17 : 47, 0.78], [small ? 7 : 19, 0.96], [small ? 2 : 6, 0.96]]) {
    soft.filter = "blur(" + (radius * scale) + "px)";
    soft.globalAlpha = amount;
    soft.drawImage(type.canvas, 0, 0);
  }
  checkContext(type);
  return [cards, soft];
}

// A lost 2D context can silently drop draws. Check after the last use,
// before resizing a temporary surface or handing off the finished frame.
function checkContext(ctx) {
  if (ctx.isContextLost?.()) throw new Error("Page illustration lost its drawing context.");
}

function drawPage(canvas, layout, plates, masks) {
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
    const h = width * masters[name].height / masters[name].width;
    context.drawImage(image, -width / 2, -h / 2, width, h);
    endTransform();
  }

  // One grain passes through seven divisions of light. Its two facets recur
  // in the selvage, the lens, the ocelli and the plumb line below the eye.
  const contour = alpha(ink, 0.91), etch = alpha(line, 0.74), brass = alpha(gold, 0.94);
  const thread = alpha(green, 0.58), shade = alpha(warm, 0.49);
  const stroke = (p, color = etch, weight = 0.65) => drawPath(p, null, color, weight);

  function lozenge(x, y, w, h, color = gold) {
    pane([[x, y - h], [x + w, y], [x, y + h], [x - w, y]], color, ink, 0.85);
    pane([[x, y - h], [x + w, y], [x, y + h]], alpha(pearl, 0.7), null);
  }

  // A pierced rivet, drawn over the intersecting rules.
  function pin(x, y, r = 3.3, color = ink) {
    disc(x, y, r + 1.15, paper);
    disc(x, y, r, pearl, color, 0.9);
    disc(x, y, r * 0.51, color);
  }

  // Group engraved lines of the same cut. Keep all joints on the same
  // polar divisions, even when only a short part of the limb is visible.
  function divisions(x, y, radius, from, to, count, length, color, weight) {
    const marks = new Path2D(), end = radius + length;
    for (let n = 0; n < count; n++) {
      const t = from + (to - from) * n / count;
      const u = cos(t), v = sin(t);
      marks.moveTo(x + radius * u, y + radius * v);
      marks.lineTo(x + end * u, y + end * v);
    }
    stroke(marks, color, weight);
  }

  function orbits(x, y, r, from = -PI, to = PI, spikes = true) {
    beginTransform(x, y);
    const span = to - from;
    const steps = span === tau ? 28 : max(3, round(r * span / 42));
    const pitch = span / steps;
    const unit = clamp(r / 148, 0.54, 1.25);
    for (const [d, color, width] of [[0, contour, 1.1], [3, gold, 0.8], [12, etch, 0.68],
                                     [16, thread, 0.56], [23, shade, 0.55]]) {
      arc(0, 0, r + d * unit, from, to, color, width);
    }
    divisions(0, 0, r + 12 * unit, from, to, steps * 14, -3 * unit, thread, 0.57);
    divisions(0, 0, r + 12 * unit, from, to, steps * 2, -6.5 * unit, warm, 0.97);
    divisions(0, 0, r, from, to, steps, 16 * unit, green, 0.98);
    for (let n = 0; n < steps; n++) {
      const a = from + n * pitch;
      if (n % 3 === 0) {
        arc(0, 0, r + 1.5 * unit, a, a + pitch, n % 2 ? green : gold, 2.45 * unit);
        arc(0, 0, r + 16 * unit, a, a + pitch * 0.5, contour, 1.52);
      }
      if (spikes && n % 4 === 1) {
        beginTransform(r * cos(a), r * sin(a), unit, a + PI / 2);
        stroke("M-12 -16L0 -28L12 -16 M0 -5V-39", green, 0.89);
        lozenge(0, -17, 3.8, 10, n % 8 === 1 ? green : gold);
        disc(0, -39, 1.72, rust);
        endTransform();
      }
    }
    for (const a of span < tau ? [from, to] : [from]) {
      beginTransform(r * cos(a), r * sin(a), unit, a + PI / 2);
      stroke("M0 5V-29", contour, 1.14);
      pin(0, -7, 3.6);
      endTransform();
    }
    endTransform();
  }

  function sun(x, y, r, detail = true) {
    beginTransform(x, y, r / 25);
    wash(0, 0, 74, 74, straw, 0.56);
    disc(0, 0, 33, paper, warm, 0.82);
    disc(0, 0, 30, straw, ink, 1.07);
    disc(0, 0, 27, gold, pearl, 1.18);
    disc(0, 0, 24.7, linear(-13, -23, 12, 24, [0, "#25382f"], [0.61, ink], [1, "#685638"]), ink, 1.2);
    const lines = new Path2D();
    for (let i = -22; i <= 22; i += 1.6) {
      const l = sqrt(23 * 23 - i * i);
      lines.moveTo(-l, i);
      lines.lineTo(l, i);
    }
    stroke(lines, alpha(straw, 0.35), 0.52);
    drawPath("M-22 4A22.4 22.4 0 0 0 22 4Q0 32 -22 4", straw);
    arc(0, 0, 19.8, 0.35, 2.79, gold, 0.89);
    stroke("M-14 0H14 M0 -17V14", alpha(straw, 0.76), 0.7);
    glint(0, 0, 10.4, pearl);
    if (detail) {
      divisions(0, 0, 33, 0, tau, 112, 3.4, warm, 0.66);
      divisions(0, 0, 33, 0, tau, 28, 8, ink, 0.88);
      for (let i = 0; i < 7; i++) {
        const a = i * tau / 7 - PI / 2;
        arc(0, 0, 39, a + 0.04, a + tau / 7 - 0.04, i % 2 ? green : gold, 1.52);
        beginTransform(0, 0, 1, a + PI / 2);
        pane([[-2.8, -39], [0, -51], [2.8, -39], [0, -35]], i ? straw : green, warm, 0.82);
        endTransform();
      }
      stroke("M0 34V78 M0 -51V-65", warm, 0.76);
      lozenge(0, 55, 2.9, 10.4);
      disc(0, 78, 1.8, rust);
    }
    endTransform();
  }

  // The straight part of each border is also the stem of the next plant.
  // Three cuts of glass share a 56-unit light. Mobile gets fewer divisions
  // so an uncoloured pane still has some open paper between its leads.
  function sheaf(compact) {
    for (const side of [-1, 1]) {
      beginTransform(0, 0, 1, 0, 1, side);
      drawPath("M2 28L12 18H22V159L13 168V56L2 67Z", alpha(pearl, 0.76), green, 1.07);
      drawPath("M13 18H22V62L13 71Z", straw, line, 1);
      drawPath("M15 22H20V58L15 63Z", gold);
      drawPath("M2 28L12 18V51L2 61Z", mist, ink, 0.88);
      stroke("M2 28V222L0 224 M26 0V164L8 182V241 M13 168L2 179", contour, 1.28);
      stroke("M2 33L17 18 M2 40L12 30 M22 36H26 M22 148H26 M21 169V194L12 203V237", etch, 0.8);
      const n = compact ? 4 : 7, step = 97 / n;
      for (let j = 0; j < n; j++) {
        const y = 81 + j * step;
        const color = j === n - 1 ? green : j === 1 ? gold : j % 3 ? paper : mist;
        pane([[2, y], [22, y - 20], [22, y - 20 + step], [2, y + step]], paper, green, 1.16);
        pane([[13, y - 11], [22, y - 20], [22, y - 11]], color, ink, 0.84);
        rule(13, y - 11, 13, y + step - 11, etch, 0.95);
        if (!compact) {
          pane([[2, y], [13, y - 11], [13, y - 8], [2, y + 3]], alpha(color, 0.82), warm, 0.68);
        }
      }
      square(21.3, 39, 5.4, 17, green, ink, 0.77);
      square(21.3, 60, 5.4, 5, gold, ink, 0.77);
      endTransform();
    }
    stroke("M0 4V36 M0 189V260", gold, 1.3);
    lozenge(0, 16, 5, 14, green);
    lozenge(0, 210, 4.5, 21);
    pin(0, 242, 4.8);
  }

  function spindle(compact) {
    // The same pointed oval is successively a husk, a lens and an eye.
    for (const side of [-1, 1]) {
      beginTransform(0, 0, 1, 0, 1, side);
      drawPath("M0 18C0 67 27 68 27 123C27 168 5 184 0 222Z", paper, contour, 1.38);
      drawPath("M0 43Q47 125 0 199Q30 125 0 43Z", side < 0 ? straw : mist, green, 0.93);
      stroke("M7 0V39L26 58V93 M17 18V44L29 56V116 M9 237V196L24 181V153", etch, 0.92);
      drawPath("M7 39V13L17 23V49Z", side === 1 ? straw : green, line, 0.9);
      stroke("M0 124H32 M0 119H27 M0 129H27", green, 1.06);
      if (!compact) {
        stroke("M0 58Q34 126 0 189 M0 66Q26 126 0 180 M0 76Q17 126 0 169", warm, 0.8);
        for (let j = 0; j < 5; j++) {
          const y = 53 + j * 7;
          rule(20, y, 26, y + 6, line, 0.74);
        }
      }
      endTransform();
    }
    stroke("M0 0V241", gold, 1.4);
    lozenge(0, 73, 4, 20, green);
    disc(0, 124, 19.4, paper, ink, 1.4);
    sun(0, 124, 11.6, false);
    lozenge(0, 179, 3.8, 19);
    pin(0, 222, 4.7);
  }

  function lantern() {
    // Stepped returns borrow the square shoulders of the lens barrel.
    drawPath("M-14 11H14V141H-14Z", paper, green, 1.2);
    for (const side of [-1, 1]) {
      beginTransform(0, 0, 1, 0, 1, side);
      const v = side < 0 ? 21 : 47;
      drawPath("M4 0V149L0 153H-1 M10 0V169L0 179", null, ink, 0.96);
      square(15, v, 10, 78, side < 0 ? mist : straw, ink, 1.15);
      square(15, v, 10, 10, side < 0 ? green : gold, ink, 0.9);
      rule(20, v + 10, 20, v + 122, etch, 0.85);
      square(15, v + 54, 10, 7, green, ink, 0.9);
      for (let j = 0; j < 4; j++) {
        square(16, v + 82 + 9 * j, 8, 8, j === 1 ? gold : paper, line, 0.76);
      }
      endTransform();
    }
    square(-16, 41, 32, 32, paper, ink, 1.62);
    square(-12, 45, 24, 24, straw, gold, 1.45);
    square(-9, 48, 18, 18, green, ink, 1.07);
    glint(0, 57, 8.3, pearl);
    square(-14, 111, 28, 28, pearl, green, 1.3);
    lozenge(0, 125, 10, 10);
    stroke("M0 139V202", gold, 1.34);
    pin(0, 179, 4);
    disc(0, 202, 2.36, rust);
  }

  function margins(start, bottom) {
    const compact = contentLeft < 36;
    const scale = clamp(contentLeft / 79, 0.27, 1.49);
    const x = min(contentLeft * 0.49, 102);
    for (const side of [-1, 1]) {
      // Reserve a narrow bed of paper below the rails. Rays can run
      // beneath a border, but cannot leave a stub on the opposite side.
      beginTransform(side === 1 ? x : pageWidth - x, start, scale, 0, 1, side);
      const veil = linear(12, 0, 36, 0, [0, alpha(paper, 0.98)], [0.48, alpha(paper, 0.9)], [1, alpha(paper, 0)]);
      const edge = x / scale;
      square(-edge, -start / scale, edge + 36, bottom / scale, veil);
      context.globalAlpha *= compact ? 0.82 : 0.92;
      const h = (bottom - start) / scale;
      const fade = linear(0, 0, 0, h, [0, alpha(green, 0)], [0.047, thread], [0.92, etch], [1, alpha(ink, 0)]);
      const rails = new Path2D();
      for (const d of compact ? [-10, 0, 10] : [-18, -10, -5, 5, 10, 18]) {
        rails.moveTo(d, 0);
        rails.lineTo(d, h);
      }
      stroke(rails, fade, compact ? 1.48 : 0.79);
      const pitch = max(470, min(h / 2.6, 596), 264 / scale);
      const rows = floor(h / pitch);
      for (let n = 0; n < rows; n++) {
        const y = (n + (side === 1 ? 0.57 : 0.43)) * h / rows;
        const kind = (n + (side === 1 ? 0 : 1)) % 3;
        const up = n % 2 !== 0;
        beginTransform(0, y, 1, up ? PI : 0);
        const length = kind === 2 ? 202 : 248;
        const half = length / 2;
        square(-19, -half, 38, length, alpha(paper, 0.97));
        stroke(`M-18 ${-half}L-10 ${-half - 8}H10L18 ${-half} M-18 ${half}L-10 ${half + 8}H10L18 ${half}`, etch, 0.85);
        stroke("M-10 -172V-145L0 -135L10 -145V-172 M-5 116V144L0 149L5 144V116", green, 1.15);
        stroke("M0 -187V-108 M0 103V187", gold, 1.18);
        pin(0, -187, 3.7, warm);
        disc(0, 187, 2.32, rust);
        beginTransform(0, -half);
        if (kind === 0) sheaf(compact);
        if (kind === 1) spindle(compact);
        if (kind === 2) lantern();
        endTransform();
        endTransform();
        if (n + 1 < rows) {
          const mid = y + h / (2 * rows);
          square(-11, mid - 12, 22, 24, paper, ink, 1);
          square(-7, mid - 8, 14, 16, n % 2 ? green : straw, warm, 0.9);
          lozenge(0, mid, 4, 7, n % 2 ? gold : green);
          rule(-18, mid, -11, mid, green, 1.2);
          rule(11, mid, 18, mid, green, 1.2);
        }
      }
      endTransform();
    }
  }

  // Section through a six-element objective. The stop is a real break in
  // the mount, with the marginal ray just inside its knife edge.
  function objective(x, y, s, angle) {
    beginTransform(x, y, s, angle);
    const axis = linear(-740, 0, 0, 0, [0, alpha(ink, 0)], [0.41, etch], [1, green]);
    rule(-740, 0, 27, 0, axis, 0.79);
    for (const sign of [-1, 1]) {
      beginTransform(0, 0);
      context.scale(1, sign);
      const mount = new Path2D("M-439 69H-406V65H-385V58H-354V54H-341V48H-317V43H-281V49H-256V44H-220V35H-196V31H-163V41H-182V52H-207V57H-227V64H-303V60H-321V68H-349V76H-395V80H-439Z");
      drawPath(mount, pearl, null);
      const cuts = new Path2D();
      for (let j = -449; j < -88; j += 3.25) {
        cuts.moveTo(j, 30);
        cuts.lineTo(j - 55, 85);
      }
      context.save();
      context.clip(mount);
      stroke(cuts, green, 0.75);
      context.restore();
      stroke(mount, ink, 1.53);
      drawPath("M-289 43H-284L-285 15H-286.5L-289 19Z", green, ink, 1.11);
      stroke("M-281 17V54H-256 M-293 37V69 M-320 43V58H-305V47", contour, 0.87);
      for (const [a, b, w, h, color] of [
        [-448, 65, 16, 18, green], [-429, 76, 19, 4, straw], [-407, 65, 6, 18, gold],
        [-379, 58, 12, 16, moss], [-356, 51, 8, 23, green], [-344, 65, 24, 6, straw],
        [-322, 44, 5, 23, gold], [-307, 52, 16, 9, green], [-274, 49, 12, 13, straw],
        [-254, 44, 5, 23, green], [-232, 46, 9, 15, gold], [-213, 35, 7, 24, green],
        [-197, 33, 5, 16, moss], [-184, 37, 32, 6, straw], [-167, 30, 11, 6, ink]
      ]) {
        square(a, b, w, h, color, ink, 1.06);
        rule(a + 1.3, b + 1.8, a + w - 1.3, b + 1.8, pearl, 0.93);
      }
      for (const [a, b] of [[-388, 69], [-268, 55], [-190, 43]]) {
        pin(a, b, 3.32, ink);
      }
      // Eighty intervals echo the 380–780 nm ruler on Home. The reverse
      // face of the scale carries the half-density division.
      const rail = new Path2D();
      const count = sign === 1 ? 80 : 40;
      const pitch = 182 / count;
      for (let i = 0; i <= count; i++) {
        const a = -439 + pitch * i;
        rail.moveTo(a, 87);
        rail.lineTo(a, 87 + (i % 10 === 0 ? 9 : i % 5 === 0 ? 6 : 3.5));
      }
      stroke(rail, line, 0.78);
      stroke("M-466 87H-245 M-439 99H-393.5 M-439 102V96 M-393.5 102V96 M-257 77H-156V48", etch, 0.76);
      drawPath("M-393.5 87l-4 -5h8Z M-257 87l-4 -5h8Z", rust);
      stroke("M-586 65H-448 M-584 62H-448 M-632 87H-490L-472 69H-448 M-287 70H-207L-186 49H-143L-114 20H-31", shade);
      for (let i = 0; i < 5; i++) {
        const a = -448 - i * 10;
        pane([[a, 65], [a, 53], [a - 3, 53], [a - 10, 65]], i % 2 ? mist : straw, ink, 0.83);
      }
      endTransform();
    }
    for (const [a, h, left, right, color] of [
      [-402, 65, 52, 6, moss], [-379, 58, -3, 37, straw], [-338, 48, 20, -7, green],
      [-269, 49, 23, 16, moss], [-239, 44, -15, 41, straw], [-190, 31, 27, 4, green]
    ]) {
      const glass = linear(0, -h, 0, h, [0, alpha(color, 0.85)], [0.32, alpha(pearl, 0.52)],
                           [0.58, alpha(paper, 0.55)], [1, alpha(color, 0.86)]);
      const element = new Path2D();
      element.moveTo(a, -h);
      element.quadraticCurveTo(a - left, 0, a, h);
      element.quadraticCurveTo(a + right, 0, a, -h);
      drawPath(element, glass, contour, 1.23);
      const bevel = new Path2D();
      bevel.moveTo(a, -h + 3);
      bevel.quadraticCurveTo(a - left + 4, 0, a, h - 3);
      stroke(bevel, pearl, 1.48);
      rule(a, -h - 12, a, h + 12, shade, 0.63);
    }
    drawPath("M-584 -48H-416L-345 -34L-286 -13L-268 -19L-229 -27L-194 -24L0 0L-194 24L-229 27L-268 19L-286 13L-345 34L-416 48H-584Z", alpha(straw, 0.15));
    for (let j = -7; j <= 7; j++) {
      const k = j / 7;
      const color = j === 0 ? rust : abs(j) === 7 ? ink : j % 3 ? gold : green;
      const ray = linear(-667, 0, -113, 0, [0, alpha(color, 0)], [0.42, alpha(color, 0.86)], [1, color]);
      trace([[-667, 48 * k], [-416, 48 * k], [-345, 34 * k], [-286, 13 * k], [-268, 19 * k],
             [-229, 27 * k], [-194, 24 * k], [0, 0]], ray, j % 7 ? 0.67 : 1.13);
      if (j % 3 === 0) pane([[-521, 48 * k - 2], [-514, 48 * k], [-521, 48 * k + 2]], color, null);
    }
    // A witness mark on the focal plane, with light continuing through it.
    stroke("M-117 -38V38 M-123 33H-111 M-123 -33H-111 M-81 -26V26", warm, 0.78);
    pin(-117, 0, 2.92, gold);
    endTransform();
  }

  // Two cubic fans share a tangent and one exact crossing. The pupil
  // covers the knot. The rising and falling envelopes have different widths.
  function bundle(x1, y1, x2, y2, width, bow, opacity) {
    const d = hypot(x2 - x1, y2 - y1);
    beginTransform(x1, y1, 1, atan2(y2 - y1, x2 - x1), opacity);
    const mid = 0.54 * d, waist = bow * 0.39;
    const branch = (v, second) => second ?
        [[mid, waist], [mid + d * 0.15, waist - bow * 0.45 - v], [d * 0.89, -bow * 0.28 - v * 0.38], [d, 0]] :
        [[0, 0], [d * 0.16, bow + v * 1.65], [mid - d * 0.15, waist + bow * 0.45 + v], [mid, waist]];
    const fan = (v) => {
      const p = new Path2D();
      p.moveTo(0, 0);
      for (const second of [false, true]) {
        const [, b, c, e] = branch(v, second);
        p.bezierCurveTo(...b, ...c, ...e);
      }
      return p;
    };
    // A cut edge follows an exact subinterval of the ray. Its first and
    // last controls are taken on the respective tangents by subdivision.
    const blend = (a, b, t) => [mix(a[0], b[0], t), mix(a[1], b[1], t)];
    function cut(p, v, second, from, to, start) {
      const [a, b, c, e] = branch(width * v, second);
      const tangent = t => {
        const left = blend(a, b, t), middle = blend(b, c, t), right = blend(c, e, t);
        return [blend(left, middle, t), blend(middle, right, t)];
      };
      const [a1, a2] = tangent(from), [b1, b2] = tangent(to);
      const origin = blend(a1, a2, from);
      if (start) p.moveTo(...origin);
      else p.lineTo(...origin);
      p.bezierCurveTo(...blend(a1, a2, to), ...blend(b1, b2, from), ...blend(b1, b2, to));
    }
    const sign = bow < 0 ? -1 : 1;
    const foil = new Path2D();
    cut(foil, -0.41 * sign, false, 0, 1, true);
    cut(foil, -0.285 * sign, false, 1, 0, false);
    cut(foil, 0.41 * sign, true, 0, 1, true);
    cut(foil, 0.285 * sign, true, 1, 0, false);
    drawPath(foil, alpha(straw, 0.47));
    if (d > 320) {
      const second = d > 750;
      const colors = [pearl, mist, moss, gold, green, straw, pearl];
      const pitch = min(0.055, 22 / d);
      for (let j = 0; j < 7; j++) {
        const t = (second ? 0.48 : 0.58) + pitch * (j - 3);
        const leaf = new Path2D();
        const end = (0.32 - sin(PI * (j + 0.5) / 7) * 0.21) * sign;
        cut(leaf, sign * 0.41, second, t, t + pitch * 0.86, true);
        cut(leaf, end, second, t - pitch * 0.6, t - pitch * 1.46, false);
        leaf.closePath();
        drawPath(leaf, alpha(colors[j], 0.86), green, 0.89);
      }
      const scallop = new Path2D();
      cut(scallop, -sign * 0.10, !second, 0.16, 0.8, true);
      cut(scallop, -sign * 0.21, !second, 0.76, 0.22, false);
      scallop.closePath();
      drawPath(scallop, alpha(moss, 0.31), warm, 0.87);
    }
    const hairlines = new Path2D();
    for (const side of [-1, 1]) {
      for (const offset of [0.1, 0.14, 0.21, 0.32, 0.35, 0.375]) {
        hairlines.addPath(fan(width * offset * side));
      }
      stroke(fan(width * 0.285 * side), brass, 1.06);
      stroke(fan(width * 0.41 * side), green, 1.21);
    }
    stroke(hairlines, line, 0.58);
    stroke(fan(0), warm, 0.8);
    beginTransform(mid, waist, clamp(width / 125, 0.56, 1.1), atan2(-bow * 0.45, d * 0.15));
    drawPath("M-35 0Q0 -22 35 0Q0 22 -35 0Z", paper, green, 1.07);
    pane([[-28, 0], [0, -8], [28, 0], [0, 8]], straw, warm, 0.84);
    stroke("M-36 0H36 M0 -21V21", ink, 0.85);
    lozenge(0, 0, 4, 15, green);
    pin(0, 0, 4.65, ink);
    disc(0, -21, 1.42, rust);
    disc(0, 21, 1.42, rust);
    endTransform();
    endTransform();
  }

  // An engraved ocellus. The pale crescent is cut from the same two
  // circles as the small phases on either side of the Chamber.
  function ocellus(x, y, r) {
    beginTransform(x, y, r / 23);
    disc(0, 0, 27, paper, ink, 1.18);
    disc(0, 0, 24.7, straw, gold, 1.06);
    divisions(0, 0, 24.6, 0, tau, 70, -5.2, warm, 0.79);
    disc(0, 0, 19.2, pearl, green, 1.59);
    disc(0, 0, 16.3, green, ink, 1.33);
    drawPath("M-15 0A15 15 0 0 0 15 0Q0 21 -15 0", straw);
    disc(0, 0, 10.1, ink, gold, 1.05);
    glint(0, 0, 7.5, pearl);
    arc(0, 0, 29.6, 0.06, 2.92, gold, 1.6);
    arc(0, 0, 29.6, 3.2, 5.94, green, 0.93);
    endTransform();
  }

  // One forewing. The first two curves follow the leading edge and the
  // eyespot of the engraving. Beyond the costa, each vein changes to
  // a straight lead. Its return is a measured flight of seven stairs.
  function forewing() {
    drawPath("M0 -19C78 -27 115 -89 246 -96Q299 -100 332 -88L390 -88L449 -29H382C344 9 228 -9 169 4Q68 23 0 -19Z",
             alpha(pearl, 0.89), contour, 1.52);
    drawPath("M42 -34C125 -95 248 -129 332 -88Q209 -115 42 -34Z", alpha(straw, 0.65), green, 1.06);
    stroke("M73 -51Q199 -133 332 -88L370 -50H427 M82 -51Q202 -129 321 -90 M94 -55Q220 -125 310 -91", etch, 0.72);
    stroke("M146 -81Q237 -117 312 -97L401 -97L460 -38H512 M172 -93Q241 -116 310 -102H424L461 -65H475", thread, 0.72);
    drawPath("M261 -96H390L450 -36H420L380 -76H307Z", alpha(mist, 0.6), ink, 1.23);
    drawPath("M267 -96H319L339 -76H307Z", straw, green, 0.98);
    drawPath("M327 -96H345L365 -76H347Z", green, ink, 0.94);
    drawPath("M338 -96H342L362 -76H358Z M386 -96H391L451 -36H446Z", gold, line, 0.62);
    stroke("M268 -92H391 M288 -85H397 M353 -96L373 -76 M359 -96L379 -76 M380 -76V-105 M390 -96V-112", contour, 0.86);
    square(375.5, -94, 9, 9, pearl, ink, 1.18);
    square(378, -91.5, 4, 4, rust);
    stroke("M190 -77C249 -101 310 -77 344 -50L361 -33H475 M223 -83C261 -88 306 -75 343 -47L360 -30H485",
           green, 1.11);
    drawPath("M101 -32C159 -63 183 -85 254 -84C197 -77 176 -37 101 -32Z", alpha(mist, 0.72), green, 1.14);
    drawPath("M162 -26Q206 -89 273 -72Q222 -70 196 -26Z", straw, warm, 0.77);
    // The thin shaded edge of each louvre is also the first line of the next.
    for (let j = 0; j < 7; j++) {
      const px = 306 + j * 13.25, top = -73 + j * 1.25, low = -40 + j;
      const color = [pearl, straw, moss, paper, gold, mist, green][j];
      pane([[px, top], [px + 12, top], [px + 45, low], [px + 33, low]],
           alpha(color, 0.88), contour, 1);
      rule(px + 3.4, top, px + 36.4, low, j === 6 ? pearl : line, 0.68);
      rule(px + 8.6, top, px + 41.6, low, j === 6 ? pearl : warm, 0.52);
      rule(px + 8.6, top, px + 8.6, -76, etch, 0.72);
    }
    drawPath("M57 -21C180 -20 237 -114 353 -33C281 12 219 -31 133 -19L69 -9Z",
             paper, ink, 1.52);
    drawPath("M180 -32Q252 -72 287 -67Q246 -60 206 -31Z", alpha(moss, 0.48), green, 0.89);
    drawPath("M193 -28Q256 -28 285 -8Q225 -17 193 -12Z", straw, warm, 0.84);
    const veins = new Path2D();
    for (let i = 0; i < 7; i++) {
      const d = 2.65 * i;
      veins.moveTo(96, -29);
      veins.bezierCurveTo(199, -20 + d * 0.51, 231, -60 + d, 269, -58 + d);
      veins.moveTo(157, -12);
      veins.bezierCurveTo(199, -24 + d, 237, -26 + d * 1.11, 280, -13 + d * 0.4);
      veins.moveTo(296, -63 + d * 1.6);
      veins.quadraticCurveTo(319, -61 + d * 1.62, 353, -33);
      veins.moveTo(298, -11 - d * 0.88);
      veins.quadraticCurveTo(321, -10 - d, 353, -33);
    }
    stroke(veins, etch, 0.61);
    // The subcostal scale breaks at the keystone and nowhere else.
    const notches = new Path2D();
    for (let i = 0; i <= 42; i++) {
      const px = 281 + i * 2.25;
      notches.moveTo(px, -97);
      notches.lineTo(px, i % 7 === 0 ? -103 : -99.5);
    }
    stroke(notches, green, 0.63);
    stroke("M97 -33H512 M279 -115V15 M284 -102V-5 M254 -68V-10 M313 -75V-9", shade, 0.7);
    ocellus(282, -37, 22.8);
    pin(249, -33, 2.85, gold);
    pin(316, -33, 2.85, gold);
    drawPath("M170 0Q291 14 353 -29H411L370 -11H343Q266 22 170 0Z", mist, green, 1.06);
    stroke("M171 4Q259 27 345 -8H392L410 -26H472 M204 12Q272 27 342 -4H411L427 -20H472", etch, 0.76);
    drawPath("M344 -11L362 -29H377L359 -11Z M381 -11L399 -29H405L387 -11Z", gold, ink, 0.96);
    stroke("M360 -25H455 M358 -21H452 M392 -11V6 M363 -34V-11 M316 7V-7", contour, 0.84);
    // An arrow that resolves into the optical axis, with no free square ends.
    stroke("M451 -36L461 -26L451 -16 M459 -36L469 -26L459 -16 M466 -36L476 -26L466 -16 M469 -26H521", ink, 1.06);
    lozenge(487, -26, 13, 3.6, green);
    pin(518, -26, 3.18, gold);
    pin(380, -105, 2.4, warm);
    disc(279, -115, 1.7, rust);
    rule(480, -33, 655, -33, linear(482, 0, 655, 0, [0, green], [1, alpha(ink, 0)]), 0.83);
  }

  // Lower cells turn the other way. Their scallop is made from the ends of
  // the veins themselves, so the narrow inlays cannot cross the outline.
  function hindwing() {
    drawPath("M0 -12Q140 -26 254 26C312 47 324 85 384 113Q302 88 250 98C123 117 64 37 0 -12Z",
             alpha(pearl, 0.76), green, 1.2);
    drawPath("M33 8Q157 -31 254 26Q148 -12 33 8Z", mist, ink, 1.06);
    const end = [[384,113],[337,102],[288,101],[248,107],[217,116],[188,120],[162,115],[139,103]];
    const branch = (p, n, reverse) => {
      const [x, y] = end[n];
      const lead = [141 - 10 * n, -31 + n * 10];
      const bend = [x - 81 + 9 * n, y - 59 - 4.5 * n];
      if (reverse) p.bezierCurveTo(...bend, ...lead, 44, -3);
      else p.bezierCurveTo(...lead, ...bend, x, y);
    };
    for (let i = 0; i < end.length - 1; i++) {
      const [x, y] = end[i], [u, v] = end[i + 1];
      const p = new Path2D();
      p.moveTo(44, -3);
      branch(p, i, false);
      p.quadraticCurveTo((x + u) / 2, min(y, v) - 13 + i * 1.6, u, v);
      branch(p, i + 1, true);
      const color = [straw, mist, pearl, straw, paper, moss, pearl][i];
      drawPath(p, alpha(color, 0.58), green, 1.12);
      context.save();
      context.clip(p);
      const tier = 63 - i * 1.5;
      const start = x - 117 + i * 5;
      const roof = start + 67;
      pane([[start, -6], [roof, tier], [roof + 32, tier], [roof + 32, tier + 9],
            [roof - 5, tier + 9], [start, 7]], i % 2 ? green : straw, ink, 0.91);
      stroke(`M${start} 1L${roof - 3} ${tier + 5}H${roof + 32}`, i % 2 ? pearl : line, 0.85);

      const cuts = new Path2D();
      for (let j = 1; j <= 6; j++) {
        const yy = v - 21 + j * 3;
        cuts.moveTo(x - 100 + j * 3.1, tier - 33 + 3.15 * j);
        cuts.bezierCurveTo(x - 54, yy - 14, x - 35, yy - 7, x, y);
      }
      stroke(cuts, warm, 0.71);
      square(roof - 16, tier + 9, 8, 8, i % 2 ? straw : mist, ink, 0.89);
      square(roof - 14, tier + 11, 4, 4, i % 2 ? gold : green);
      rule(roof - 12, tier + 17, roof - 12, v, warm, 0.84);
      context.restore();
      if (i > 0) {
        rule(x, y, x + 7, y + 12, warm, 0.8);
        disc(x + 7, y + 12, 1.66, i % 2 ? green : gold);
      }
    }
    drawPath("M61 27C111 14 184 25 218 91C148 90 104 73 61 27Z", paper, ink, 1.42);
    drawPath("M74 32Q158 35 218 91Q134 70 74 32Z", mist, green, 0.8);
    stroke("M74 32L218 91L244 109 M105 62Q160 92 218 91 M197 64Q134 16 73 27", line, 0.93);
    ocellus(165, 59, 14.5);
    stroke("M156 13C299 12 313 98 403 119 M185 11C303 15 321 95 407 115 M210 11C329 23 333 101 433 117",
           thread, 0.72);
    // Project the stepped joint back onto the tip of the longest cell.
    stroke("M315 22L358 65H390L416 91 M323 22L359 58H405 M368 81V-11 M363 74V-11", shade, 0.78);
    drawPath("M333 40L348 55H358L343 40Z", straw, green, 0.83);
    stroke("M335 40L350 55 M339 40L354 55 M363 74L384 95V113", line, 0.63);
    disc(416, 91, 1.65, rust);
    pin(368, 58, 3.48, green);
    lozenge(392, 109, 8, 2.86, gold);
    disc(433, 117, 1.87, rust);
  }

  function imago(x, y, s, angle) {
    beginTransform(x, y, s, angle);
    wash(0, 0, 426, 175, mist, 0.53);
    orbits(0, -6, 142, -PI, PI, false);
    disc(0, -6, 136, alpha(paper, 0.55), warm, 0.76);
    stroke("M0 -198V192 M-182 -6H182 M-71 41L93 -27 M71 41L-93 -27", green, 0.84);
    for (const side of [-1, 1]) {
      beginTransform(0, 0, 1, 0, 1, side);
      stroke("M0 -146L72 -74V87L28 131H0 M0 -136L68 -68V80L20 128H0", warm, 0.79);
      drawPath("M0 -9C14 -91 51 -120 117 -124C71 -91 66 -55 0 -9Z", alpha(straw, 0.57), green, 1.17);
      stroke("M0 -9Q85 -109 117 -124 M0 -9Q40 -98 117 -124 M0 -9Q68 -63 117 -124", line, 0.73);
      pin(72, -74, 3.2);
      hindwing();
      forewing();
      // Close the basal cells around the two inner eyes. The pivot is
      // shared with the horizontal light ray of the outer cell.
      drawPath("M3 -18C56 -48 102 -79 173 -44Q116 -2 3 -18Z", paper, ink, 1.12);
      drawPath("M5 -17Q70 -25 134 72Q41 66 5 -17Z", alpha(mist, 0.94), green, 1.16);
      stroke("M0 -18Q83 -64 173 -44 M0 -18Q87 -17 173 -44 M13 -16Q64 -7 134 72 M13 -16Q39 35 134 72 M15 -18L173 -44", warm, 0.85);
      for (let j = 0; j < 5; j++) {
        const d = 2.85 * j;
        rule(104, -44 + d, 173, -44, etch, 0.68);
        rule(66, 29 + d, 134, 72, etch, 0.68);
      }
      // Keep all five centres even when the engraving is absent.
      ocellus(96.8, -31.4, 20.3);
      ocellus(64.2, 32.8, 13.6);
      stroke("M0 -18Q29 68 0 108 M0 -18Q54 66 0 108 M0 -18Q87 98 0 108", green, 1.06);
      dust(303, -25, 197, 138, 34);
      endTransform();
    }
    lozenge(0, -102, 5.4, 27, green);
    lozenge(0, 117, 5.4, 27);
    pin(0, 170, 3.8, gold);
    lozenge(0, -165, 3.8, 14, green);
    disc(0, -198, 1.65, rust);
    disc(0, 192, 1.65, rust);
    sun(0, -18, 19.42);
    plate("imago", 0, 0, 404, 0.94);
    endTransform();
  }

  // A fan of seven reeds springs from the eye in the hair. Each quill
  // ends on the upright of its window, tangent to the central half-round.
  function plume(x, y, s, angle) {
    beginTransform(x, y, s, angle);
    const colors = [green, mist, straw, pearl, moss, gold, straw];
    for (let i = 0; i < 7; i++) {
      const px = 119 + i * 32;
      const shoulder = -139 + i * 21;
      const height = [70, 112, 80, 146, 115, 68, 51][i];
      const cap = shoulder - height;
      const curve = (d, p) => {
        p.moveTo(0, 0);
        p.bezierCurveTo(64, -66 + 13.6 * i, px + d, shoulder + 94, px + d, shoulder);
        p.lineTo(px + d, cap);
      };
      const leaf = new Path2D();
      curve(0, leaf);
      leaf.lineTo(px + 21, cap);
      leaf.lineTo(px + 21, shoulder);
      leaf.bezierCurveTo(px + 21, shoulder + 94, 64, -58 + 13.6 * i, 0, 0);
      drawPath(leaf, alpha(colors[i], i % 2 ? 0.41 : 0.27), contour, 1.14);
      const veins = new Path2D();
      for (const d of [4, 7, 17]) curve(d, veins);
      stroke(veins, etch, 0.7);
      const crown = new Path2D();
      crown.moveTo(px - 4, shoulder - 4);
      crown.lineTo(px - 4, cap);
      crown.arc(px + 10.5, cap, 14.5, PI, tau);
      crown.lineTo(px + 25, shoulder + 18);
      stroke(crown, green, 0.96);
      square(px, cap, 21, 21, paper, ink, 1.3);
      square(px + 3.5, cap + 3.5, 14, 14, colors[i], line, 0.84);
      if (i % 3 === 0) lozenge(px + 10.5, cap + 10.5, 4, 6);
      if (i % 2) {
        rule(px + 10.5, cap - 43, px + 10.5, cap, warm, 0.76);
        pin(px + 10.5, cap - 43, 3.2);
        for (let j = 0; j < 5; j++) {
          square(px + 16, cap + 28 + j * 9, 9, 9, j === 3 ? gold : j ? paper : green, line, 0.87);
        }
      }
      pane([[px, shoulder], [px + 21, shoulder - 21], [px + 21, shoulder - 8], [px, shoulder + 13]],
           colors[6 - i], ink, 1.03);
      rule(px, shoulder + 5, px + 21, shoulder - 16, warm, 0.66);
    }
    // Long down-curled barbs leave an open interval below the fan.
    drawPath("M0 0C173 -36 195 104 348 32Q290 88 209 66C124 38 108 -1 0 0Z", alpha(straw, 0.49), green, 1.19);
    drawPath("M0 0C148 -3 149 108 290 107C131 137 129 12 0 0Z", alpha(mist, 0.69), warm, 1.07);
    stroke("M0 0C165 -28 202 108 348 32 M0 0C143 -22 207 113 348 32 M0 0C122 2 153 126 290 107 M0 0C118 1 152 134 290 107", etch, 0.77);
    stroke("M103 8L212 117V191L250 229V296 M113 11L218 116V187L255 224V282 M156 48H414 M169 54H399 M185 70H381 M317 -34V94", thread, 0.8);
    pin(317, 54, 4.1);
    pin(250, 229, 3, warm);
    endTransform();
  }

  function breath(x, y, s) {
    beginTransform(x, y, s);
    wash(180, 108, 360, 290, straw, 0.31);
    wash(324, 168, 195, 264, mist, 0.43);
    plume(214, 141, 1, 0);
    // The light traverses the brass ring a breath away from the mouth.
    orbits(162, 122, 182, -3.83, 1.53);
    for (let i = 0; i < 4; i++) {
      arc(162, 122, 214 + 4.5 * i, -3.37 - i * 0.04, -1.16 + i * 0.07, thread, 0.65);
    }
    divisions(162, 122, 214, -3.12, -2.04, 89, 13, shade, 0.64);
    arc(162, 122, 208, -3.28, -2.8, gold, 1.98);
    arc(162, 122, 208, -2.63, -2.16, green, 1.6);
    stroke("M162 -167V-39 M171 -144V-60 M257 -90V23L306 72H516 M263 -94V21L308 66H531", etch, 0.75);
    pin(257, -41, 4.5, warm);
    lozenge(162, -94, 5, 14);
    // A slip of gold follows the limb, leaving daylight below her chin.
    arc(162, 122, 176, 2.19, 3.14, warm, 0.94);
    arc(162, 122, 173, 2.38, 2.98, gold, 1.85);
    divisions(162, 122, 176, 2.23, 2.75, 35, -7, shade, 0.59);
    objective(-64, 34, 0.93, 0.16);
    for (let i = -3; i <= 3; i++) {
      const d = i * 6;
      trace([[-64 + d, -226], [-64 + d, -18], [-64, 34], [9, 72 + d * 0.63]],
            i === 0 ? warm : alpha(i % 2 ? green : gold, 0.71), i === 0 ? 1.1 : 0.73);
    }
    stroke("M-82 -86H-46V-60L-64 -42L-82 -60Z M-82 -72H-46 M-82 -68H-46", green, 1.1);
    lozenge(-64, -67, 6, 14, green);
    pin(-64, -18, 3.8, gold);
    wash(-3, 67, 48, 29, straw, 0.69);
    dust(-6, 66, 34, 24, 35);
    dust(-49, 31, 110, 93, 86);
    sun(-64, 34, 21);
    glint(-5, 66, 8, gold);
    disc(6, 72, 1.65, rust);
    // The missing plate still leaves the profile of an optical chamber.
    stroke("M214 -38V284L162 336V433 M224 -44V290L169 345V407 M214 141H358L413 196V306", thread, 0.9);
    ocellus(214, 141, 23);
    plate("breath", 157, 196, 314, 0.90);
    arc(214, 141, 33, -1.28, 1.33, alpha(straw, 0.88), 0.68);
    arc(214, 141, 39, -1.18, 1.35, alpha(gold, 0.95), 1.16);
    for (const [i, color] of [[-2, warm], [-1, gold], [0, ink], [2, green]]) {
      const d = i * 5;
      trace([[253, 141 + d], [309 - d * 0.42, 141 + d], [398 - d, 230 + d * 0.42], [398 - d, 424]],
            alpha(color, 0.78), i ? 0.8 : 1.26);
    }
    pin(309, 141, 4, green);
    stroke("M388 424L398 434L408 424 M393 424L398 429L403 424 M398 434V459", green, 0.86);
    lozenge(398, 437, 3.65, 12, green);
    pin(398, 459, 3.48, gold);
    endTransform();
  }

  // The inverted figure hangs between two plummets. The two filaments
  // under the palms share a horizontal tangent where they meet the sun.
  function descent(x, y, s) {
    beginTransform(x, y, s);
    wash(0, 149, 371, 201, straw, 0.43);
    disc(0, 134, 118, alpha(paper, 0.79), green, 1.16);
    orbits(0, 134, 117, -1.31, PI + 1.31);
    disc(0, 134, 112, null, gold, 1.58);
    disc(0, 134, 104, null, etch, 0.73);
    divisions(0, 134, 104, 0, tau, 168, 8, shade, 0.74);
    // A sevenfold rose under the crown, with a sharp inner cusp to
    // distinguish the two interlocking sets of petals.
    for (let j = 0; j < 7; j++) {
      beginTransform(0, 134, 1, (j + 0.5) * tau / 7);
      drawPath("M0 0Q-47 -58 0 -104Q47 -58 0 0Z", alpha(straw, 0.27), warm, 0.96);
      stroke("M0 -8Q-29 -59 0 -101Q29 -59 0 -8 M0 -5V-104", etch, 0.71);
      lozenge(0, -89, 3.8, 11, j % 3 ? straw : moss);
      pin(0, -72, 2.71, green);
      endTransform();
    }
    for (const sign of [-1, 1]) {
      beginTransform(0, 0, 1, 0, 1, sign);
      // The glass above the shoulders borrows the descending pleat of
      // the drapery. It breaks into open steps before reaching the hands.
      stroke("M78 -189V6L153 81H309L348 42V-97 M86 -174V5L158 77H306L341 42V-76", thread, 0.75);
      for (let j = 0; j < 7; j++) {
        const a = 91 + j * 15, top = -113 + j * 9;
        const h = [49, 37, 19, 34, 65, 50, 25][j];
        const k = [green, mist, gold, pearl, straw, moss, paper][j];
        pane([[a, top], [a + 11, top + 11], [a + 11, h - 11], [a, h]], alpha(k, 0.69), green, 0.97);
        pane([[a, h + 5], [a + 11, h - 6], [a + 11, h + 5], [a, h + 16]],
             j % 3 ? pearl : gold, contour, 0.97);
        rule(a + 4, top - 8, a + 4, h - 4, etch, 0.74);
        rule(a, h + 16, a, h + 71, line, 0.7);
        if (j % 2 === 0) lozenge(a, h + 68, 3, 10, j ? green : straw);
      }
      stroke("M176 93H334L382 45H435 M176 98H339L387 50H428 M176 109H413 M176 112H376 M176 115H361", thread, 0.77);
      stroke("M243 96V-133 M258 64V-149 M278 86V-68 M304 158V-99 M293 128V-62", shade, 0.91);
      beginTransform(291, -59, 0.68);
      lantern();
      endTransform();
      stroke("M0 280H167L292 155V95 M0 284H170L296 158V95 M0 290H172L302 160V106", thread, 0.81);
      stroke("M0 260C116 260 155 259 261 205 M0 264C126 264 174 259 261 205 M0 271C154 271 189 257 261 205", green, 1.02);
      drawPath("M143 263Q222 253 261 205L214 247Z", alpha(straw, 0.69), warm, 0.85);
      stroke("M261 155V314 M252 205H270 M229 260H308", warm, 0.85);
      pin(261, 205, 14, green);
      sun(261, 205, 9.3, false);
      lozenge(261, 260, 3.6, 14);
      pin(261, 296, 3.1, gold);
      disc(261, 314, 1.7, rust);
      pin(292, 109, 3.5);
      dust(264, 203, 47, 42, 37);
      for (let j = 0; j < 7; j++) {
        const a = j * 12.5;
        const u = j * 5, h = -140 - j * 8;
        pane([[a, 2], [a + 12.5, 2], [u + 5, -81], [u + 5, h - 8], [u, h], [u, -81]],
             [pearl, straw, mist, moss, pearl, gold, mist][j], line, 0.93);
        rule(a + 5, -1, u + 2, -81, warm, 0.7);
      }
      endTransform();
    }
    stroke("M-35 -196L0 -224L35 -196 M-35 -183L0 -211L35 -183 M0 -224V-81", green, 1.05);
    lozenge(0, -210, 4.6, 14, green);
    pin(0, -140, 6.2, warm);
    plate("descent", 0, 114.55, 550, 0.95, PI);
    square(-88, -5, 176, 9, straw, ink, 1.15);
    rule(-88, -3, 88, -3, pearl, 1.22);
    for (let j = -7; j <= 7; j++) {
      lozenge(j * 11.6, -0.5, 4.1, j % 3 ? 3.8 : 7.3, j % 3 ? green : gold);
    }
    dust(0, 251, 85, 44, 49);
    sun(0, 260, 14);
    endTransform();
  }

  // Fourteen seed chambers alternating long and short, one pair for
  // each leaf of the diaphragm. The blades clear the sleeper by 8 units.
  function eclipse(x, y, r) {
    beginTransform(x, y, r / eclipseRadius);
    wash(0, 0, 386, 402, mist, 0.53);
    disc(0, 0, 174, pearl, ink, 1.33);
    orbits(0, 0, 175, -PI, PI, false);
    disc(0, 0, 168, null, gold, 1.83);
    divisions(0, 0, 169, 0, tau, 280, 5, warm, 0.69);
    for (let j = 0; j < 14; j++) {
      beginTransform(0, 0, 1, j * tau / 14);
      const color = j % 2 ? mist : straw;
      drawPath("M0 -88C-58 -126 -23 -149 0 -168C23 -149 58 -126 0 -88Z", color, green, 1.35);
      drawPath("M0 -94Q-41 -125 0 -166Q41 -125 0 -94Z", paper, warm, 0.89);
      drawPath("M0 -108Q-23 -131 0 -165Q23 -131 0 -108Z", j % 2 ? straw : moss, ink, 1.03);
      stroke("M0 -108Q-15 -131 0 -165Q15 -131 0 -108Z M0 -107V-183", line, 0.66);
      for (const sign of [-1, 1]) {
        beginTransform(0, 0, 1, 0, 1, sign);
        stroke("M7 -109L27 -129V-157L10 -174V-191L0 -201 M7 -103L31 -127V-159L14 -176V-189", green, 0.74);
        drawPath("M19 -156L30 -145V-135L19 -146Z", j % 2 ? gold : mist, ink, 0.84);
        disc(23, -137, 1.57, green);
        endTransform();
      }
      pin(0, -138, 5.2, green);
      if (j % 2 === 0) {
        stroke("M0 -169V-256 M-6 -192V-218L0 -230L6 -218V-192", green, 0.86);
        lozenge(0, -207, 4, 17, gold);
        pin(0, -236, 3.9);
        disc(0, -256, 1.89, rust);
      } else {
        lozenge(0, -189, 4.7, 14, green);
      }
      endTransform();
    }
    disc(0, 0, 119, green, ink, 1.27);
    disc(0, 0, 115, null, pearl, 1.46);
    for (let j = 0; j < 7; j++) {
      beginTransform(0, 0, 1, j * tau / 7);
      drawPath("M0 -113A113 113 0 0 1 88.35 -70.46Q68 -3 25 78Q59 -45 0 -113Z",
               j % 3 === 1 ? straw : mist, ink, 1.2);
      stroke("M8 -110Q55 -47 31 65 M14 -110Q56 -51 34 58 M20 -108Q57 -48 37 55", etch, 0.72);
      pin(39, -94, 4.5);
      endTransform();
    }
    disc(0, 0, 84, ink, straw, 1.85);
    disc(0, 0, 80, null, gold, 1.56);
    // A closed guilloché leaves an open centre for the sleeping figure.
    const tracery = new Path2D();
    for (let j = 0; j < 56; j++) {
      tracery.moveTo(77 * cos(j * PI / 56), 77 * sin(j * PI / 56));
      tracery.ellipse(0, 0, 77, 42, j * PI / 56, 0, tau);
    }
    stroke(tracery, alpha(straw, 0.69), 0.45);
    disc(0, 0, 39.5, null, warm, 0.9);
    glint(0, 0, 14, pearl);
    dust(0, 0, 68, 61, 43);
    plate("sleep", 0, 0, sleepWidth);
    glint(-63, -46, 10, pearl);
    disc(0, 0, 72, null, straw, 0.65);
    endTransform();
  }

  // One transit from dark to light. The terminator is the projected
  // meridian of a sphere, opening from a fine crescent to a full disk.
  function phase(x, y, radius, turn) {
    beginTransform(x, y, radius / 10);
    disc(0, 0, 11.6, paper, warm, 0.9);
    disc(0, 0, 10, green, ink, 0.86);
    const limb = new Path2D();
    limb.arc(0, 0, 9.5, -PI / 2, PI / 2);
    const w = cos(turn * PI);
    limb.ellipse(0, 0, 9.5 * abs(w), 9.5, 0, PI / 2, 1.5 * PI, w >= 0);
    drawPath(limb, straw, gold, 0.72);
    endTransform();
  }

  // Inside the stock register the light passes through its own negative.
  // Two opposed cones use the same pair of chords. The seven phases are
  // read back, much smaller, at the sides of the Chamber.
  function transit(x, y, r) {
    beginTransform(x, y, r / 145);
    orbits(0, 0, 145, -0.5, 5, false);
    const chord = sqrt(145 * 145 - 120 * 120);
    const ribs = new Path2D();
    for (const sign of [-1, 1]) {
      const h = 120 * sign;
      pane([[-chord, h], [0, -h], [chord, h]], alpha(sign > 0 ? moss : straw, 0.21), green, 0.94);
      for (let j = 0; j < 16; j++) {
        const a = sign * (chord - j * 2.45);
        ribs.moveTo(a, h);
        ribs.lineTo(0, -h);
      }
    }
    stroke(ribs, alpha(warm, 0.52), 0.56);
    stroke("M0 -196V196 M-134 0H147 M-156 -5H-102 M-156 5H-102 M102 5H156 M102 -5H156", line, 0.82);
    lozenge(0, -168, 4.5, 14, green);
    lozenge(0, 168, 4.5, 14);
    for (const a of [-chord, chord]) {
      pin(a, -120, 4, green);
      pin(a, 120, 4, gold);
    }
    disc(0, 0, 97, null, warm, 0.8);
    arc(0, 0, 104, PI / 2, 1.5 * PI, gold, 1.68);
    divisions(0, 0, 104, PI / 2, 1.5 * PI, 84, -7, etch, 0.66);
    for (let j = 0; j < 7; j++) {
      const a = PI * (j + 0.5) / 7 + PI / 2;
      phase(100.5 * cos(a), 100.5 * sin(a), 8.6, j / 6);
    }
    pin(0, 196, 3.2);
    pin(0, -196, 3.2);
    sun(0, 0, 35);
    endTransform();
  }

  // The Chamber. Fourteen coffers on each arc leave a port on the optical
  // axis. The lens section under the engraving completes the path while the
  // plate is still loading on Home.
  function chamberDial(r, fine) {
    beginTransform(0, 0, r / 115);
    const weight = fine ? 1 : 1.47;
    disc(0, 0, 119, pearl, ink, 1.88);
    disc(0, 0, 115.5, straw, gold, 1.16);
    for (const angle of [PI, 0]) {
      beginTransform(0, 0, 1, angle);
      const a = 0.217, b = PI - a, pitch = (b - a) / 14;
      for (const [d, color, width] of [[121.5, gold, 1.95], [125, ink, 1.24], [139, green, 1.9], [143, warm, 0.95]]) {
        arc(0, 0, d, a, b, color, width * weight);
      }
      for (let j = 0; j < 14; j++) {
        beginTransform(0, 0, 1, a + pitch * (j + 0.5) - PI / 2);
        drawPath("M-10.55 126L-11.7 138H11.7L10.55 126Z",
                 j % 3 === 0 ? moss : j % 3 === 1 ? straw : pearl, ink, 1.17 * weight);
        drawPath("M-7 128L-7.5 135.7H7.5L7 128Z", j % 3 === 0 ? mist : paper, green, 0.78 * weight);
        if (fine) stroke("M7 128H-7L-7.5 136", ink, 1.28);
        endTransform();
      }
      divisions(0, 0, 144, a, b, fine ? 112 : 70, 5.6, etch, 1.04 * weight);
      divisions(0, 0, 144, a, b, 14, 9.3, ink, 1.69);
      for (const side of [-1, 1]) {
        beginTransform(0, 0, 1, side * pitch * 4);
        drawPath("M0 119L-7 140L0 162L7 140Z", green, ink, 1.36);
        lozenge(0, 140, 4, 10, straw);
        pin(0, 159, 3.8, gold);
        endTransform();
      }
      stroke("M0 110V164M-8 157H8", green, 1.35);
      lozenge(0, 139, 6.1, 14.4, green);
      pin(0, 156, 3.4, warm);
      endTransform();
    }
    disc(0, 0, 111, paper, contour, 1.42);
    drawPath("M-97 -52Q-141 0 -97 52Q-54 0 -97 -52Z", mist, ink, 1.52);
    drawPath("M-8 -47Q-47 0 -8 47Q28 0 -8 -47Z", alpha(straw, 0.73), ink, 1.86);
    for (let i = -5; i <= 5; i++) {
      trace([[-114, i * 5.2], [-78, 0], [-8, -i * 7.9], [38, 0], [96, i * 6]], i % 2 ? green : gold, 1.1);
    }
    pin(-78, 0, 4.2, ink);
    arc(0, 0, 102, -0.64, 0.64, green, 2);
    divisions(0, 0, 102, -0.63, 0.63, 42, -5, warm, 1.08);
    plate("chamber", 0, 0, 230, 0.985);
    endTransform();
  }

  function chamber(x, y, scale, radius) {
    // Match the two lens trains to the nearest line of type. Their outer
    // pins end at 565 units with the lunar phases or 330 without them.
    let left = x - contentLeft - 4;
    const right = contentRight - x - 4;
    for (const [a, b, w, h] of layout.clear) {
      if (b > y + scale * 44 || b + h < y - scale * 44 || a + w >= x) continue;
      left = min(left, x - (a + w) - (small ? 5 : 12));
    }
    const reach = min(left, right);
    const fit = (space, length) => min(space / length, (space - 1.77 * radius) / (length - 122));
    const withPhases = fit(reach, 565), lensOnly = fit(reach, 330);
    const minimum = min(0.55, scale * 0.68);
    const pairedLenses = withPhases < minimum && lensOnly >= minimum;
    if (pairedLenses) scale = min(scale, lensOnly);
    else if (withPhases >= minimum) scale = min(scale, withPhases);

    beginTransform(x, y, scale);
    const r = radius / scale;
    // The rays meet at 122 units. Shift that point out for a larger eye.
    const shift = max(0, 1.77 * r - 122);
    wash(0, 0, 278, r * 2.7, straw, 0.39);
    for (const side of [-1, 1]) {
      beginTransform(0, 0, 1, 0, 1, side);
      const space = side < 0 ? left : right;
      const phases = !pairedLenses && fit(space, 565) >= scale;
      const lens = phases || fit(space, 330) >= scale - 0.0001;
      if (!lens && space < (shift + 126) * scale) {
        const edge = min(shift + 119, max(1.23 * r, space / scale - 4));
        for (let i = -3; i <= 3; i++) {
          rule(0.91 * r, i * 0.082 * r, edge, 0, i === 0 ? gold : green, i ? 1.06 : 1.75);
        }
        lozenge(r * 1.135, 0, 0.115 * r, 0.056 * r, side < 0 ? straw : green);
        pin(edge, 0, 3.8, green);
        endTransform();
        continue;
      }
      context.translate(shift, 0);
      const rim = r - shift, span = 122 - rim;
      // The two edges of the pierced leaf return to the same focus.
      for (const flip of [-1, 1]) {
        beginTransform(0, 0);
        context.scale(1, flip);
        const joint = rim + span * 0.49;
        const leaf = new Path2D();
        leaf.moveTo(rim - 0.43 * r, r * 0.92);
        leaf.bezierCurveTo(rim + 0.08 * r, r * 1.03, joint, 0.25 * r, 122, 0);
        leaf.bezierCurveTo(joint, 0.47 * r, rim + 0.04 * r, 1.26 * r, rim - 0.52 * r, 1.07 * r);
        leaf.closePath();
        drawPath(leaf, alpha(flip < 0 ? straw : mist, 0.58), green, 0.93);
        const vein = new Path2D();
        vein.moveTo(rim - 0.46 * r, r * 0.985);
        vein.bezierCurveTo(rim + 0.075 * r, r * 1.12, joint, 0.35 * r, 122, 0);
        stroke(vein, warm, 0.64);
        const bearing = rim + 0.43 * span;
        trace([[rim - 0.33 * r, 1.14 * r], [rim - 0.087 * r, 1.14 * r], [bearing, 0.59 * r], [112, 0.59 * r]], etch, 0.74);
        trace([[bearing, 0.59 * r], [bearing + 0.136 * r, 0.454 * r], [110, 0.454 * r], [122, 0]], thread, 0.69);
        pin(bearing, 0.59 * r, 2.32, green);
        lozenge(112, 0.59 * r, 4.6, 1.8, flip === 1 ? straw : gold);
        endTransform();
      }

      // Register the left rays with the pupil and the right rays with
      // the projected temple in the cutaway.
      const ray = (h) => {
        const beam = new Path2D();
        const rise = h * r * (side < 0 ? 0.013 : 0.0095);
        beam.moveTo(r * (side < 0 ? 0.70 : 0.61) - shift, 0);
        beam.lineTo(rim - 0.08 * r, rise);
        beam.bezierCurveTo(rim + span * 0.23, rise * 1.04, 99, h * 0.18, 122, 0);
        return beam;
      };
      if (!lens) {
        for (let i = -5; i <= 5; i++) {
          stroke(ray(i * 6.58), i % 2 ? warm : green, i === 0 ? 1.2 : 0.81);
        }
        pin(122, 0, 4.2, green);
        const end = min(211, space / scale - shift - 6);
        if (end > 142) {
          rule(127, 0, end, 0, green, 1.04);
          lozenge((end + 122) * 0.5, 0, (end - 122) * 0.27, 3, gold);
          pin(end, 0, 2.1, ink);
        }
        endTransform();
        continue;
      }
      if (!phases) {
        context.save();
        const bounds = new Path2D();
        bounds.rect(-2 * r, -2 * r, 2 * r + 321, 4 * r);
        context.clip(bounds);
      }
      // The caustic at the corner of the eye opens into a second,
      // much smaller, set of refracted rays.
      drawPath("M122 0Q176 -11 227 -32L321 0L227 32Q176 11 122 0Z", alpha(straw, 0.26));
      const fine = new Path2D();
      for (let j = -7; j <= 7; j++) {
        const h = j * 4.7;
        const beam = ray(h);
        beam.bezierCurveTo(149, -h * 0.21, 186, -h * 0.5, 227, -h);
        beam.lineTo(321, 0);
        beam.lineTo(386, h * 0.34);
        beam.lineTo(476, 0);
        if (j % 7 === 0) stroke(beam, j ? green : warm, 1.13);
        else if (j % 3 === 0) stroke(beam, gold, 0.91);
        else fine.addPath(beam);
      }
      stroke(fine, etch, 0.61);
      for (const flip of [-1, 1]) {
        beginTransform(0, 0);
        context.scale(1, flip);
        drawPath("M140 7Q206 24 226 44L247 44L311 12L257 30H220Q204 21 140 7Z",
                 flip > 0 ? straw : mist, green, 0.94);
        stroke("M138 10Q173 22 205 44H187L162 19 M189 38H264L312 14 M196 41H268L322 14 M259 46L308 22H360L378 13H453",
               etch, 0.7);
        drawPath("M290 36L306 28H361L345 36Z", green, ink, 0.85);
        drawPath("M330 36L346 28H354L338 36Z", gold, warm, 0.62);
        stroke("M380 18H448L460 6H484L490 0 M371 22H451L469 4H502", thread, 0.78);
        endTransform();
      }
      // A section through a stepped annular lens.
      drawPath("M227 -35V35L218 26H223L216 17H221Q211 0 221 -17H216L223 -26H218Z",
               alpha(moss, 0.56), ink, 1.28);
      drawPath("M230 -34Q258 0 230 34Z", alpha(straw, 0.45), green, 1.1);
      stroke("M230 -27Q252 0 230 27 M227 -53V53 M215 -44H242 M215 44H242", etch, 0.69);
      pin(227, -44, 3.2);
      pin(227, 44, 3.2);
      rule(321, -46, 321, 46, line, 0.82);
      pin(321, 0, 5, gold);
      for (let i = 0; i < 7; i++) {
        const px = 350 + i * 18;
        const r = 4.22 + 3.3 * sin(i * PI / 6);
        phase(px, 0, r, (i + 0.25) / 6.5);
      }
      lozenge(484, 0, 15, 3.62);
      stroke("M497 0H558 M487 4H548L558 0L548 -4H487", green, 0.85);
      pin(558, 0, 3.8, green);
      rule(564, 0, 823, 0, linear(564, 0, 823, 0, [0, warm], [1, alpha(ink, 0)]), 0.93);
      dust(120, 0, 101, 57, 34);
      if (!phases) {
        context.restore();
        rule(321, -46, 321, 46, ink, 1.12);
        for (const flip of [-1, 1]) {
          lozenge(321, flip * 32, 3.8, 8.5, flip < 0 ? straw : gold);
          pin(321, flip * 46, 2.4, green);
        }
        pin(321, 0, 5, gold);
      }
      endTransform();
    }
    chamberDial(r, radius > 61);
    endTransform();
  }

  function landing() {
    const photo = box(".comparison"), modules = box(".landing-modules");
    const stages = box(".chain-card"), stocks = box(".stock-pictures");
    const foot = box(".site-foot");
    const {columns, ceiling, breathX: x, breathY: y, breathSize: size, cx, cy, er, dx, dy, descentSize,
           mx, my, mothSize, ex, ey, lensScale, eyeRadius} = homeGeometry(layout);
    const hx = contentLeft + (contentRight - contentLeft) * 0.42, hy = stages.y + stages.h * 0.52;
    const axis = stocks.y + stocks.h * 0.55;
    const endY = foot.y - (small ? 58 : 66);
    // Each exposure passes into the next at one identifiable focus.
    // The long bundles are drawn first so every aperture sits over its rays.
    bundle(x + 214 * size, y + 141 * size, cx, cy, er * 0.61, -min(pageWidth, 1680) * 0.1, 0.67);
    bundle(cx, cy, dx, dy - 140 * descentSize, er * 0.76, -min(pageWidth, 1680) * 0.081, 0.75);
    bundle(dx, dy + 260 * descentSize, hx, hy, min(144, pageWidth * 0.21), -36, 0.68);
    bundle(hx, hy, mx, my - 18 * mothSize, min(148, pageWidth * 0.21), 114, small ? 0.52 : 0.71);
    bundle(mx, my + 53 * mothSize, ex, ey, min(214, pageWidth * 0.2), pageWidth * 0.13, small ? 0.46 : 0.67);
    if (columns) {
      // A single pendant, registered to the gap between the two panels.
      const rail = (photo.r + modules.x) / 2;
      const span = ceiling - photo.y;
      const top = photo.y + 0.19 * span, end = ceiling - 0.28 * span;
      rule(rail, top, rail, end, warm, 0.82);
      for (const d of [-7, -4, 4, 7]) {
        trace([[rail, top], [rail + d, top + 18], [rail + d, end - 18], [rail, end]], thread, 0.68);
      }
      pin(rail, top, 2.7, gold);
      pin(rail, end, 2.7, gold);
      for (let j = 0; j < 2; j++) {
        const pos = mix(top, end, j === 0 ? 0.26 : 0.74);
        beginTransform(rail, pos, 0.365, j ? PI : 0);
        square(-19, -117, 38, 234, paper);
        beginTransform(0, -124);
        if (j) sheaf(true);
        else spindle(true);
        endTransform();
        endTransform();
      }
    }
    eclipse(cx, cy, er);
    breath(x, y, size);
    objective(hx, hy, min(0.94, pageWidth / 1380), PI + 0.12);
    orbits(hx, hy, min(pageWidth * 0.19, 163), 0.34, tau - 0.34);
    sun(hx, hy, 32);
    descent(dx, dy, descentSize);
    const moonX = pageWidth * 0.34, moonR = min(149, pageWidth * 0.16);
    bundle(moonX, axis, ex, ey, moonR * 0.62, -69, 0.58);
    transit(moonX, axis, moonR);
    imago(mx, my, mothSize, columns ? -0.153 : -0.1);
    // The final weight hangs from the optical centre of the Chamber.
    const scale = clamp((endY - ey) / 302, 0.48, 1.05);
    for (const side of [-1, 1]) {
      beginTransform(ex, ey, scale, 0, 0.86, side);
      const h = (endY - ey) / scale;
      for (const d of [0, 4, 11, 14]) {
        const a = 38 + d;
        trace([[0, 0], [a, a + 8], [a, h - 24 - d], [0, h - 4.5]],
              d === 4 ? gold : green, d === 4 ? 1.02 : 0.76);
      }
      lozenge(42, h - 48, 4.2, 17, green);
      pin(42, h - 28, 3.75);
      endTransform();
    }
    chamber(ex, ey, lensScale, eyeRadius);
    sun(ex, endY, 10.7);
    dust(ex, endY, 81, 31, 43);
    margins(22, foot.y);
  }

  // Noctua. The spindle, the sight line and the two pupils are registered
  // to the engraving. One drawing unit is 3.95 pixels of the master plate.
  const perchY = (1137.5 - 315) / 3.95;

  function nightDial() {
    beginTransform(0, -69);
    disc(0, 0, 13, paper, warm, 0.75);
    disc(0, 0, 11, ink, gold, 1.65);
    drawPath("M2.6 -8.4A8.8 8.8 0 1 0 7.6 4.5A8.4 8.4 0 0 1 2.6 -8.4Z", straw);
    glint(3.2, -2.4, 3.9, pearl);
    rule(0, -22, 0, -12, green, 0.96);
    pin(0, -22, 2.3, rust);
    endTransform();
  }

  // A cut through the diaphragm at either end of the perch. The inner
  // polygon changes size with the corresponding aperture in the portrait.
  function irisWheel(x, y, opening) {
    beginTransform(x, y);
    disc(0, 0, 16, paper, ink, 1.1);
    disc(0, 0, 14.2, straw, gold, 1.9);
    disc(0, 0, 11.6, ink);
    const pitch = tau / 7, a = pitch - PI / 2;
    // The trailing edge is the next blade's leading edge, reversed.
    const cx = (opening + 3) * sin(pitch) - 3 * cos(pitch);
    const cy = -(opening + 3) * cos(pitch) - 3 * sin(pitch);
    for (let i = 0; i < 7; i++) {
      beginTransform(0, 0, 1, i * pitch);
      const p = new Path2D();
      p.moveTo(0, -opening);
      p.quadraticCurveTo(-3, -opening - 3, 0, -11.2);
      p.arc(0, 0, 11.2, -PI / 2, a);
      p.quadraticCurveTo(cx, cy, cos(a) * opening, sin(a) * opening);
      p.closePath();
      drawPath(p, i % 2 ? moss : green, pearl, 0.54);
      pin(0, -13.1, 0.78, warm);
      endTransform();
    }
    glint(0, 0, opening * 0.86, pearl);
    endTransform();
  }

  // The lens section starts at the optical axis of the corresponding eye.
  // The engraved rims hide the inner ends of the rays.
  function owlObjective(eyeX, reach, compact) {
    const r = compact ? 61 : 69;
    for (const [d, color, weight] of [[0, ink, 1.18], [3, gold, 0.94], [10, green, 0.73], [14, shade, 0.58]]) {
      arc(eyeX, 0, r + d, -1.05, 1.31, color, weight);
    }
    divisions(eyeX, 0, r + 10, -1.02, 1.22, compact ? 28 : 70, -3.1, etch, compact ? 1 : 0.63);
    divisions(eyeX, 0, r + 10, -1.02, 1.22, 14, -6.9, warm, 1);
    if (compact) {
      rule(eyeX, 0, 113, 0, green, 1.5);
      pin(eyeX + r + 4, 0, 4.2, gold);
      return;
    }
    const stop = min(241, reach - 6);
    const focus = max(174, stop - 25);
    for (let j = -3; j <= 3; j++) {
      const h = 5 * j;
      trace([[eyeX, 0], [126, h * 0.84], [149, h], [focus, 0], [stop, -h * 0.36]],
            j === 0 ? rust : j % 2 ? brass : thread, j === 0 ? 1.06 : 0.72);
    }
    drawPath("M126 -15Q115 0 126 15Q135 0 126 -15Z", alpha(mist, 0.49), green, 0.95);
    drawPath("M149 -18H154Q150 0 154 18H149Q138 0 149 -18Z", alpha(straw, 0.33), ink, 1);
    for (const side of [-1, 1]) {
      const p = d => d * side;
      trace([[114, p(17)], [136, p(17)], [140, p(21)], [158, p(21)], [161, p(18)], [174, p(18)]], green, 0.88);
      rule(122, p(22), 141, p(22), etch, 0.65);
      rule(126, p(15), 126, p(26), green, 0.79);
      square(123, p(13), 6, p(4), green, ink);
      square(147, p(17), 9, p(4), gold, ink);
      rule(149, p(21), 149, p(30), etch, 0.78);
      pin(149, p(30), 2.6, green);
    }
    pin(focus, 0, 3.2, gold);
    rule(stop, -8.5, stop, 8.5, etch, 0.85);
    lozenge(stop, 0, 2.9, 6, green);
    if (reach > stop + 24) {
      rule(stop + 3, 0, reach, 0, thread, 0.8);
      rule(stop + 12, 3, reach - 12, 3, shade, 0.56);
      pin(reach, 0, 2.1, rust);
    }
  }

  // Each vane returns from the upright to the next feather joint. Keep
  // the stepped heads on the same pitch as the graduations on the perch.
  function owlFan() {
    stroke("M124 205V184L159 149V98 M128 205V186L166 148V122", contour, 0.96);
    stroke("M180 144L144 180V195 M184 140V163L155 192V195", thread, 0.76);
    lozenge(124, 188, 3.6, 8.4);
    pin(184, 140, 2.35);
    for (let i = 0; i < 4; i++) {
      const x = 138 + i * 18, y = 42 + i * i * 5;
      const heel = 89 + i * 24;
      const glass = [green, straw, mist, gold][i];
      const p = new Path2D();
      p.moveTo(81, heel);
      p.bezierCurveTo(x - 21, heel, x - 6, heel - 18, x - 6, y + 23);
      p.lineTo(x - 6, y + 6);
      p.lineTo(x, y);
      p.lineTo(x + 6, y + 6);
      p.lineTo(x + 6, y + 23);
      p.bezierCurveTo(x + 6, heel - 12, x - 14, heel + 14, 81, heel + 14);
      p.closePath();
      drawPath(p, paper, green, 1.1);
      const mid = new Path2D();
      mid.moveTo(81, heel + 7);
      mid.bezierCurveTo(x - 18, heel + 7, x, heel - 15, x, y + 23);
      mid.lineTo(x, y);
      stroke(mid, warm, 0.73);
      pane([[x - 6, y + 6], [x, y], [x + 6, y + 6], [x + 6, y + 27],
            [x - 6, y + 39]], glass, ink, 0.85);
      pane([[x, y], [x + 6, y + 6], [x + 6, y + 27], [x, y + 33]], alpha(pearl, 0.54), line, 0.64);
      rule(x - 6, y + 13, x + 6, y + 13, contour, 0.82);
      rule(x, y, x, y - 10, green, 0.85);
      pin(x, y - 11.3, 1.85, i === 3 ? rust : warm);
      const filament = new Path2D();
      filament.moveTo(x + 9.5, y + 10);
      filament.bezierCurveTo(x + 9.5, heel, x - 12, heel + 18, 83, heel + 18);
      stroke(filament, etch, 0.69);
    }
  }

  function owlRail() {
    stroke("M108 40V48L118 58V172L110 180V208 M116 40V46L123 53V175L115 183V196", green, 1.14);
    drawPath("M108 48L118 58V111L113 106V79L108 74Z", mist, ink, 0.92);
    drawPath("M108 48L118 58V75L108 65Z", straw, green, 1);
    rule(113, 53, 113, 70, warm, 0.94);
    lozenge(118, 144, 5, 14, green);
    pin(113, 190, 2.6, gold);
  }

  function noctua(x, y, s, compact, leftReach, rightReach) {
    beginTransform(x, y, s);
    wash(0, 58, 210, 216, straw, 0.32);
    if (compact) {
      orbits(0, 40, 108, -PI, 0, false);
    } else {
      // Stop at the ends of the sight rather than crossing the lens seats.
      orbits(0, 79, 147, -PI + 0.81, -0.81, false);
    }
    nightDial();
    for (const side of [-1, 1]) {
      beginTransform(0, 0, 1, 0, 1, side);
      const eyeX = side < 0 ? 34.55 : 35.1;
      const reach = side < 0 ? leftReach : rightReach;
      owlObjective(eyeX, reach, compact);
      if (compact) {
        owlRail();
      } else {
        owlFan();
        dust(185, 33, 39, 43, 26);
      }
      beginTransform(0, perchY);
      const end = compact ? 121 : 190, hub = compact ? 110 : 150;
      rule(78, 0, end, 0, warm, compact ? 3.25 : 2);
      if (compact) {
        pin(hub, 0, 4.6, green);
      } else {
        square(82, -3.5, 52, 7, straw, ink, 0.84);
        rule(81, -1.6, 134, -1.6, pearl, 1.13);
        for (let n = 0; n < 20; n++) {
          const v = 93 + n * 2;
          rule(v, 3.5, v, n % 5 ? 7 : 10, green, n % 5 ? 0.67 : 1);
        }
        stroke("M100 18H124L136 6H173L180 0 M111 22H133L146 9 M165 -5H179L188 0", etch, 0.81);
        irisWheel(hub, 0, side < 0 ? 5.3 : 2.55);
        rule(hub, 16, hub, 31, green, 1.05);
        lozenge(hub, 26, 3.1, 7.9);
        pin(hub, 37, 2, rust);
        pin(end, 0, 2.5);
      }
      endTransform();
      endTransform();
    }
    plate("owl", 0, (1343 / 2 - 315) / 3.95, 1171 / 3.95);
    endTransform();
  }

  function manualOwl() {
    const span = contentRight - contentLeft;
    const lede = box(".chapter-lede");
    const title = endOfText("h1"), label = endOfText(".kicker"), text = endOfText(".chapter-lede");
    const beside = contentRight - text >= 318;
    const top = box(".site-head").b + 13;
    const bottom = (beside ? box(".manual-index").y : lede.y) - 13;
    // At small sizes the narrow tuft can sit just beside the kicker, then
    // the broader wing opens into the space beside the shorter title.
    const available = max(0, min(1.09, (bottom - top) / 340, (contentRight - title - 12) / 240,
                                 (contentRight - label - 12) / 209));
    const sleeper = manualEclipse(layout);
    const x = beside ? max(contentLeft + span * 0.724, (text + contentRight) / 2) :
                       min(contentRight - 126 * available,
                           max(contentLeft + span * 0.715, (max(label, title) + contentRight) / 2));
    const s = beside ? min(available, (contentRight - x) / 207, (x - text - 15) / 200) : available;
    const y = (top + bottom) / 2 - s * 90.3;
    if (s > 0) {
      const left = min(430, (x - max(label, title) - 24) / s);
      const right = (contentRight - x - 10) / s;
      const compact = min(left, right) < 195;
      // The short setting closes at the perch so the lede has clear paper.
      if (beside) {
        bundle(x - (compact ? 110 : 150) * s, y + perchY * s, sleeper.x, sleeper.y, 88 * s, -64, 0.55);
      }
      noctua(x, y, s, compact, left, right);
    }
    eclipse(sleeper.x, sleeper.y, sleeper.radius);
  }

  function inside() {
    const foot = box(".site-foot");
    const sheet = layout.sheet;
    const y = box("main").y;
    const narrow = pageWidth <= 640;
    const s = clamp((contentRight - contentLeft) / 1300, 0.3, 1);
    const x = narrow ? contentRight - 62 : contentLeft + (contentRight - contentLeft) * 0.745;
    const clear = box(".site-head").b + 11;

    if (sheet) {
      objective(pageWidth * 0.54, 18, max(0.42, s * 0.6), 0.21);
      sun(pageWidth * 0.54, 18, 11);
      plume(pageWidth * 0.54, 18, s, 0.35);
    } else if (layout.manual) {
      manualOwl();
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
      const {radius, start, eyeY} = chapterEye(layout);
      const eyeX = clamp(x, start + radius * 1.34, contentRight - radius * 1.34 - 3);
      if (radius > 0) chamber(eyeX, eyeY, narrow ? 0.43 : s, radius);
    }
    if (!sheet) {
      const px = pageWidth * 0.55;
      const scale = clamp(s * 0.79, 0.41, 0.76);
      beginTransform(px, foot.y - 215 * scale - 11, scale);
      lantern();
      endTransform();
    }
    margins(y - 50, foot.y);
  }


  function reserve() {
    masks ??= clearance(layout, raster);
    context.save();
    context.globalCompositeOperation = "destination-out";
    // Use the cheaper enlargement for the masks only. restore() keeps
    // plates and grain at high.
    if (separate) context.imageSmoothingQuality = "medium";
    for (const mask of masks) context.drawImage(mask.canvas, 0, 0, pageWidth, pageHeight);
    context.restore();
    masks.forEach(checkContext);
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
  // Keep the heading clear while the first plate is still in flight.
  if ((home && !plates.breath) || (layout.manual && !plates.owl)) {
    context.clearRect(0, 0, pageWidth, home ? box(".comparison").y : box(".manual-index").y);
  }
  checkContext(context);
}
