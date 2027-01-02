// Stock pages: the Stocks page's filters, the register's opening position, the
// comparison with a second stock in the scenes and on the charts, chart tabs and
// the value readout. Progressive enhancement only: every page is complete
// without it. Lines and positions come from the generator; this script draws
// nothing from profile data itself.
"use strict";

(() => {
  const storageKey = (name) => `film-juicer-stocks-${name}`;

  // Session storage carries the filters and the chart choice from page to page.
  function recall(name) {
    try {
      return window.sessionStorage.getItem(storageKey(name));
    } catch {
      return null;
    }
  }

  function remember(name, value) {
    try {
      window.sessionStorage.setItem(storageKey(name), value);
    } catch {
      // Storage may be unavailable; the choice then lasts for this page only.
    }
  }

  function setupFacets() {
    const bar = document.querySelector("[data-facets]");
    const items = [...document.querySelectorAll("[data-material]")];
    if (!bar || items.length === 0) {
      return;
    }
    const buttons = [...bar.querySelectorAll("[data-facet]")];
    const count = document.querySelector("[data-stock-count]");
    const empty = document.querySelector("[data-no-match]");
    const groups = [...document.querySelectorAll("[data-stock-group]")];
    const state = {};
    for (const facet of ["material", "use"]) {
      const stored = recall(facet);
      const offered = buttons.some((button) => button.dataset.facet === facet && button.dataset.value === stored);
      state[facet] = offered ? stored : "";
    }
    const apply = () => {
      for (const button of buttons) {
        button.setAttribute("aria-pressed", String(button.dataset.value === state[button.dataset.facet]));
      }
      let shown = 0;
      for (const item of items) {
        const visible =
          (state.material === "" || item.dataset.material === state.material) &&
          (state.use === "" || item.dataset.use === state.use);
        item.hidden = !visible;
        if (visible) {
          shown += 1;
        }
      }
      // A group without a match leaves, and the others say how many they show.
      for (const group of groups) {
        const stocks = [...group.querySelectorAll("[data-material]")];
        const left = stocks.filter((stock) => !stock.hidden).length;
        group.hidden = left === 0;
        group.toggleAttribute("data-pair", shown === 2 && left === 2);
        group.querySelector("[data-group-count]").textContent =
          left === stocks.length ? `${left} stocks` : `${left} of ${stocks.length} stocks`;
      }
      count.textContent = `${shown} of ${items.length} stocks shown`;
      empty.hidden = shown > 0;
      remember("material", state.material);
      remember("use", state.use);
    };
    bar.addEventListener("click", (event) => {
      const button = event.target.closest("[data-facet]");
      if (button) {
        state[button.dataset.facet] = button.dataset.value;
        apply();
      }
    });
    empty.querySelector("[data-facet-reset]").addEventListener("click", () => {
      state.material = "";
      state.use = "";
      apply();
    });
    bar.hidden = false;
    apply();
    // From here on a screen reader announces the count when a filter changes
    // it, but not on every page load.
    count.setAttribute("role", "status");
  }

  // Centre the sheet's stock once the names have their final line breaks.
  function showCurrentRecord() {
    const list = document.querySelector("[data-register-list]");
    if (!list) {
      return;
    }
    // Narrow sheets hide the register. Wait for its first real layout,
    // then leave its scroll position to the reader.
    const observer = new ResizeObserver(async () => {
      if (!list.clientHeight) {
        return;
      }
      await document.fonts.ready;
      if (list.clientHeight) {
        observer.disconnect();
        if (!list.scrollTop) {
          centreCurrentRecord(list);
        }
      }
    });
    observer.observe(list);
  }

  function centreCurrentRecord(list) {
    const box = list.getBoundingClientRect();
    const record = list.querySelector("[aria-current]").getBoundingClientRect();
    const middle = (box.top + Math.min(box.bottom, window.innerHeight)) / 2;
    list.scrollTop += (record.top + record.bottom) / 2 - middle;

    // At either scroll limit the stock may be off centre. Use the actual
    // position to uncover any name cut in two by the pinned material heading.
    const edge = box.top + list.querySelector(".register-material").getBoundingClientRect().height;
    const first = [...list.querySelectorAll(".record")].find((row) => row.getBoundingClientRect().bottom > edge + 1);
    if (first) {
      list.scrollTop += Math.min(0, first.getBoundingClientRect().top - edge);
    }
  }

  function setupTabs(tabs) {
    const figures = [...document.querySelectorAll("figure[data-chart]")];
    const buttons = [...tabs.querySelectorAll("[data-chart-tab]")];
    const show = (slug) => {
      for (const button of buttons) {
        button.setAttribute("aria-pressed", String(button.dataset.chartTab === slug));
      }
      for (const figure of figures) {
        figure.hidden = figure.dataset.chart !== slug;
      }
      remember("chart", slug);
    };
    tabs.addEventListener("click", (event) => {
      const button = event.target.closest("[data-chart-tab]");
      if (button) {
        show(button.dataset.chartTab);
      }
    });
    const stored = recall("chart");
    show(buttons.some((button) => button.dataset.chartTab === stored) ? stored : buttons[0].dataset.chartTab);
    tabs.hidden = false;
  }

  // Keeps each key's result; a failed one is forgotten, so asking again retries it.
  function kept(load) {
    const results = new Map();
    return (key) => {
      if (!results.has(key)) {
        const result = load(key);
        result.catch(() => results.delete(key));
        results.set(key, result);
      }
      return results.get(key);
    };
  }

  // The second stock's lines, dashed over the charts.
  function setupOverlay(charts, compareData) {
    const status = charts.querySelector("[data-chart-status]");
    const figures = [...charts.querySelectorAll("figure[data-chart]")];
    let latest = 0;
    const draw = (data) => {
      for (const figure of figures) {
        for (const path of figure.querySelectorAll("[data-compare-paths] path")) {
          path.setAttribute("d", data ? data.paths[figure.dataset.chart][path.dataset.series] : "");
        }
        figure.querySelector("[data-compare-name]").textContent = data ? data.name : "";
        figure.querySelector("[data-compare-legend]").hidden = !data;
      }
    };
    return async (stock) => {
      latest += 1;
      const request = latest;
      draw(null);
      status.textContent = "";
      if (!stock) {
        return;
      }
      try {
        const data = await compareData(stock.key);
        if (request === latest) {
          draw(data);
        }
      } catch {
        if (request === latest) {
          status.textContent = `The curves of ${stock.name} could not be loaded.`;
        }
      }
    };
  }

  // The second stock's scenes, laid over the sheet's own and switched with two
  // buttons. The four pictures, the credit and the pressed button change
  // together, and only once all four pictures are ready.
  function setupScenes(section, compareData, overlay) {
    const bar = section.querySelector("[data-scene-switch]");
    const [first, second] = bar.querySelectorAll("button");
    const secondName = section.querySelector("[data-scene-other]");
    const [firstCredit, secondCredit] = section.querySelectorAll(".scene-credit");
    const status = section.querySelector("[data-scene-status]");
    const chartsHint = section.querySelector("[data-scene-charts]");
    const scenes = [...section.querySelectorAll(".scene")];
    const own = scenes.map((scene) => scene.querySelector("img").getAttribute("src"));
    let stock = null;
    let placed = null;
    let pending = null;
    let wanted = false;

    const show = (useSecond) => {
      for (const image of section.querySelectorAll("[data-scene-second]")) {
        image.hidden = !useSecond;
      }
      firstCredit.classList.toggle("is-behind", useSecond);
      secondCredit.classList.toggle("is-behind", !useSecond);
      first.setAttribute("aria-pressed", String(!useSecond));
      second.setAttribute("aria-pressed", String(useSecond));
    };

    // Keep only the current set of four. Releasing in-flight image sources
    // also lets the browser stop doing work for a superseded selection.
    function cancel() {
      if (pending) {
        for (const image of pending) image.removeAttribute("src");
        pending = null;
      }
      status.classList.remove("scene-loading");
      status.textContent = "";
    }

    async function showSecond() {
      wanted = true;
      if (placed === stock) {
        show(true);
        return;
      }
      if (pending) return;
      const images = [];
      pending = images;
      status.classList.add("scene-loading");
      status.textContent = `Loading ${stock.switchName}. Showing A.`;
      try {
        const {scenes: set} = await compareData(stock.key);
        if (pending !== images) return;
        const sources = set.versionedImages ?? set.images;
        for (const [number, source] of sources.entries()) {
          const image = scenes[number].querySelector("img").cloneNode();
          image.loading = "eager";
          image.src = source;
          images.push(image);
        }
        if (images.length !== scenes.length) throw new Error("Incomplete comparison");
        await Promise.all(images.map((image) => image.decode()));
        if (pending !== images) return;
        pending = null;
        status.classList.remove("scene-loading");
        images.forEach((image, number) => {
          image.dataset.sceneSecond = "";
          scenes[number].querySelector("img").after(image);
        });
        secondCredit.innerHTML = set.credit;
        secondCredit.hidden = false;
        placed = stock;
        const same = set.images.every((source, number) => source === own[number].split("?")[0]);
        status.textContent = same ? `${stock.name}’s sheet shows these same pictures.` : "";
        show(true);
      } catch {
        if (pending !== images) return;
        cancel();
        status.textContent = `Could not load ${stock.switchName}. Press B to try again.`;
      }
    }

    first.addEventListener("click", () => {
      wanted = false;
      if (pending) cancel();
      show(false);
    });
    second.addEventListener("click", () => {
      if (!stock) return;
      if (!placed && !pending) overlay(stock);
      showSecond();
    });
    return (next, reveal) => {
      cancel();
      // Both selectors and the chart advance together. Return to the labelled
      // A set immediately, never leave the old B under the new selection.
      stock = next;
      placed = null;
      wanted = Boolean(stock) && (wanted || reveal);
      bar.hidden = !stock;
      chartsHint.hidden = !stock;
      section.toggleAttribute("data-comparing", Boolean(stock));
      secondName.textContent = stock?.switchName ?? "";
      show(false);
      for (const image of section.querySelectorAll("[data-scene-second]")) image.remove();
      secondCredit.replaceChildren();
      secondCredit.hidden = true;
      if (wanted) showSecond();
    };
  }

  // One second stock for the whole sheet: either selector sets both, so the
  // scenes and the charts always compare the same two.
  function setupCompare(charts) {
    const selects = [...document.querySelectorAll("[data-compare]")];
    // Only the displayed label changes. The full option text supplies the credit.
    const compact = window.matchMedia("(width < 22.5em)");
    const labelOptions = () => {
      for (const option of document.querySelectorAll("[data-compare] option[data-switch-name]")) {
        option.label = compact.matches ? option.dataset.switchName : option.text;
      }
    };
    compact.addEventListener("change", labelOptions);
    labelOptions();

    const version = new URL(document.currentScript.src).search;
    const compareData = kept(async (key) => {
      const response = await fetch(`${charts.dataset.compareData}${encodeURIComponent(key)}.json${version}`);
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      return response.json();
    });
    const overlay = setupOverlay(charts, compareData);
    const scenes = setupScenes(document.querySelector("[data-scenes]"), compareData, overlay);
    const warning = document.querySelector("[data-comparison-warning]");
    const choose = (select) => {
      const [option] = select.selectedOptions;
      const stock = select.value ? { key: select.value, name: option.text, switchName: option.dataset.switchName } : null;
      for (const other of selects) {
        other.value = select.value;
      }
      if (warning) warning.hidden = !option?.hasAttribute("data-reversal");
      overlay(stock);
      scenes(stock, select.dataset.compare === "scenes");
    };
    for (const select of selects) {
      select.addEventListener("change", () => choose(select));
    }
    // A selection the browser restored after navigating back.
    const restored = selects.find((select) => select.value !== "");
    if (restored) {
      choose(restored);
    }
    for (const control of document.querySelectorAll("[data-compare-control]")) {
      control.hidden = false;
    }
  }

  function setupReadout(figure) {
    const plot = figure.querySelector(".chart-plot");
    const frame = plot.parentElement;
    const readout = figure.querySelector("[data-chart-readout]");
    // Spoken for keyboard steps only, so a pointer moving over the chart does not flood it.
    const announce = figure.querySelector("[data-chart-announce]");
    const table = figure.querySelector("table");
    const cursor = plot.querySelector("[data-chart-cursor]");
    const line = cursor.querySelector("line");
    const dots = [...cursor.querySelectorAll("circle")];
    const headings = [...table.tHead.rows[0].cells].slice(1).map((cell) => cell.textContent);
    // Positions in the table are thousandths of the plot area's width or height.
    const rows = [...table.tBodies[0].rows].map((row) => ({
      x: Number(row.dataset.x) / 10,
      label: row.cells[0].textContent,
      cells: [...row.cells].slice(1).map((cell) => ({ text: cell.textContent, y: Number(cell.dataset.y) / 10 })),
    }));
    const hint = readout.textContent;
    let index = 0;
    let visible = false;

    const show = (next, spoken = false) => {
      const sample = Math.max(0, Math.min(rows.length - 1, next));
      if (visible && index === sample && !spoken) return;
      visible = true;
      index = sample;
      const row = rows[index];
      line.setAttribute("x1", `${row.x}%`);
      line.setAttribute("x2", `${row.x}%`);
      dots.forEach((dot, column) => {
        const { y } = row.cells[column];
        dot.setAttribute("visibility", Number.isNaN(y) ? "hidden" : "visible");
        if (!Number.isNaN(y)) {
          dot.setAttribute("cx", `${row.x}%`);
          dot.setAttribute("cy", `${y}%`);
        }
      });
      cursor.removeAttribute("display");
      const heading = document.createElement("strong");
      heading.textContent = `${figure.dataset.reading.replace("{x}", row.label)}:`;
      const values = row.cells.map((cell, column) => `${headings[column]} ${cell.text}`).join(" · ");
      readout.replaceChildren(heading, " ", values);
      if (spoken) {
        announce.textContent = readout.textContent;
      }
    };
    const hide = () => {
      visible = false;
      cursor.setAttribute("display", "none");
      readout.textContent = hint;
      announce.textContent = "";
    };
    // The stored sample nearest a mouse, pen or finger.
    const showAt = (event) => {
      const box = plot.getBoundingClientRect();
      const x = ((event.clientX - box.left) / box.width) * 100;
      show(rows.reduce((best, row, candidate) => (Math.abs(row.x - x) < Math.abs(rows[best].x - x) ? candidate : best), 0));
    };

    // A finger reads the chart with a tap or by sliding sideways. Moving up or
    // down scrolls the page, which the style sheet leaves to the browser.
    let touch = null;
    frame.addEventListener("pointerdown", (event) => {
      touch = event.pointerType === "touch" ? { x: event.clientX, y: event.clientY, sliding: false } : null;
    });
    frame.addEventListener("pointermove", (event) => {
      if (event.pointerType === "touch" && touch) {
        const across = Math.abs(event.clientX - touch.x);
        touch.sliding ||= across > 8 && across > Math.abs(event.clientY - touch.y);
      }
      if (event.pointerType !== "touch" || touch?.sliding) {
        showAt(event);
      }
    });
    frame.addEventListener("click", showAt);
    frame.addEventListener("pointerleave", (event) => {
      if (event.pointerType !== "touch" && document.activeElement !== plot) {
        hide();
      }
    });
    // Focus from a click or tap leaves the reading to showAt.
    plot.addEventListener("focus", () => {
      if (plot.matches(":focus-visible")) {
        show(index);
      }
    });
    plot.addEventListener("blur", hide);
    plot.addEventListener("keydown", (event) => {
      const moves = {
        ArrowLeft: index - 1,
        ArrowRight: index + 1,
        PageDown: index - 10,
        PageUp: index + 10,
        Home: 0,
        End: rows.length - 1,
      };
      if (event.key in moves) {
        event.preventDefault();
        show(moves[event.key], true);
      }
    });
    plot.setAttribute("tabindex", "0");
    readout.hidden = false;
  }

  setupFacets();
  showCurrentRecord();
  const charts = document.querySelector("[data-compare-data]");
  if (charts) {
    setupTabs(charts.querySelector("[data-chart-tabs]"));
    setupCompare(charts);
  }
  for (const figure of document.querySelectorAll("figure[data-chart]")) {
    setupReadout(figure);
  }
})();
