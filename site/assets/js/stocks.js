// Stock pages: register filters, chart tabs, the compare overlay and the value
// readout. Progressive enhancement only: every page is complete without it.
// Lines and pixel positions come from the generator; this script draws nothing
// from profile data itself.
"use strict";

(() => {
  const storageKey = (name) => `film-juicer-stocks-${name}`;

  // Session storage carries filters and the chart choice between sheets.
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
    const items = [...document.querySelectorAll(".register-list li")];
    if (!bar || items.length === 0) {
      return;
    }
    const buttons = [...bar.querySelectorAll("[data-facet]")];
    const count = document.querySelector("[data-register-count]");
    const empty = document.querySelector("[data-register-empty]");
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
      count.textContent = `${shown} of ${items.length} records shown`;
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

  function setupTabs(controls) {
    const figures = [...document.querySelectorAll("figure[data-chart]")];
    const buttons = [...controls.querySelectorAll("[data-chart-tab]")];
    const show = (slug) => {
      for (const button of buttons) {
        button.setAttribute("aria-pressed", String(button.dataset.chartTab === slug));
      }
      for (const figure of figures) {
        figure.hidden = figure.dataset.chart !== slug;
      }
      remember("chart", slug);
    };
    controls.addEventListener("click", (event) => {
      const button = event.target.closest("[data-chart-tab]");
      if (button) {
        show(button.dataset.chartTab);
      }
    });
    const stored = recall("chart");
    show(buttons.some((button) => button.dataset.chartTab === stored) ? stored : buttons[0].dataset.chartTab);
  }

  function setupCompare(select) {
    const provenance = document.querySelector("[data-compare-provenance]");
    const figures = [...document.querySelectorAll("figure[data-chart]")];
    let latest = 0;
    const clear = () => {
      for (const figure of figures) {
        for (const path of figure.querySelectorAll("[data-compare-paths] path")) {
          path.setAttribute("d", "");
        }
        figure.querySelector("[data-compare-legend]").hidden = true;
      }
      provenance.hidden = true;
      provenance.replaceChildren();
    };
    const showProvenance = (data) => {
      const label = document.createElement("b");
      label.textContent = "Dashed";
      const digest = document.createElement("code");
      digest.textContent = data.digest;
      provenance.replaceChildren(label, ` ${data.file} · profile ${data.version} · SHA-256 `, digest);
      provenance.hidden = false;
    };
    const load = async () => {
      const key = select.value;
      latest += 1;
      const request = latest;
      clear();
      if (key === "") {
        return;
      }
      try {
        const response = await fetch(`${select.dataset.curves}${encodeURIComponent(key)}.json`);
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`);
        }
        const data = await response.json();
        if (request !== latest) {
          return;
        }
        for (const figure of figures) {
          const paths = data.paths[figure.dataset.chart];
          for (const path of figure.querySelectorAll("[data-compare-paths] path")) {
            path.setAttribute("d", paths[path.dataset.series]);
          }
          figure.querySelector("[data-compare-name]").textContent = data.name;
          figure.querySelector("[data-compare-legend]").hidden = false;
        }
        showProvenance(data);
      } catch {
        if (request === latest) {
          provenance.textContent = `The comparison with ${select.selectedOptions[0].text} could not be loaded.`;
          provenance.hidden = false;
        }
      }
    };
    select.addEventListener("change", load);
    // A restored selection after navigating back.
    if (select.value !== "") {
      load();
    }
  }

  function setupReadout(figure) {
    const svg = figure.querySelector(".chart-plot");
    const readout = figure.querySelector("[data-chart-readout]");
    // Spoken for keyboard steps only, so a pointer moving over the chart does not flood it.
    const announce = figure.querySelector("[data-chart-announce]");
    const table = figure.querySelector("table");
    const cursor = svg.querySelector("[data-chart-cursor]");
    const line = cursor.querySelector("path");
    const dots = [...cursor.querySelectorAll("circle")];
    const headings = [...table.tHead.rows[0].cells].map((cell) => cell.textContent);
    const rows = [...table.tBodies[0].rows].map((row) => ({
      x: Number(row.dataset.x),
      label: row.cells[0].textContent,
      cells: [...row.cells].slice(1).map((cell) => ({ text: cell.textContent, y: cell.dataset.y })),
    }));
    const hint = "Point at the chart, or focus it and use the arrow keys, to read the stored samples.";
    let index = 0;

    const show = (next, spoken = false) => {
      index = Math.max(0, Math.min(rows.length - 1, next));
      const row = rows[index];
      line.setAttribute("transform", `translate(${row.x} 0)`);
      dots.forEach((dot, column) => {
        const y = row.cells[column].y;
        dot.setAttribute("visibility", y === undefined ? "hidden" : "visible");
        if (y !== undefined) {
          dot.setAttribute("cx", String(row.x));
          dot.setAttribute("cy", y);
        }
      });
      cursor.removeAttribute("display");
      const values = row.cells.map((cell, column) => `${headings[column + 1]} ${cell.text}`);
      readout.textContent = [`${headings[0]} ${row.label}`, ...values].join(" · ");
      if (spoken) {
        announce.textContent = readout.textContent;
      }
    };
    const hide = () => {
      cursor.setAttribute("display", "none");
      readout.textContent = hint;
      announce.textContent = "";
    };
    const nearest = (x) => {
      let best = 0;
      for (let candidate = 1; candidate < rows.length; candidate += 1) {
        if (Math.abs(rows[candidate].x - x) < Math.abs(rows[best].x - x)) {
          best = candidate;
        }
      }
      return best;
    };

    svg.setAttribute("tabindex", "0");
    svg.addEventListener("pointermove", (event) => {
      const matrix = svg.getScreenCTM();
      if (matrix) {
        show(nearest(new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse()).x));
      }
    });
    svg.addEventListener("pointerleave", () => {
      if (document.activeElement !== svg) {
        hide();
      }
    });
    svg.addEventListener("focus", () => show(index));
    svg.addEventListener("blur", hide);
    svg.addEventListener("keydown", (event) => {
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
    readout.textContent = hint;
    readout.hidden = false;
  }

  setupFacets();
  const controls = document.querySelector("[data-sheet-controls]");
  if (controls) {
    setupTabs(controls);
    setupCompare(controls.querySelector("[data-compare]"));
    controls.hidden = false;
  }
  for (const figure of document.querySelectorAll("figure[data-chart]")) {
    setupReadout(figure);
  }
})();
