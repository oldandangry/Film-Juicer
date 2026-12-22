// Landing page comparison divider and manual exhibit switches. Progressive
// enhancement only: without this script the comparison rests at its midpoint,
// its caption gives no instructions, and every exhibit variant is shown.
"use strict";

(() => {
  for (const figure of document.querySelectorAll("[data-comparison]")) {
    const range = figure.querySelector("[data-comparison-range]");
    const handle = figure.querySelector("[data-comparison-handle]");
    const after = figure.querySelector("[data-comparison-after]");
    const divider = figure.querySelector("[data-comparison-divider]");
    const hint = figure.querySelector("[data-comparison-hint]");
    const update = () => {
      const split = Number(range.value);
      after.style.clipPath = `inset(0 0 0 ${split}%)`;
      divider.style.left = `${split}%`;
      handle.style.left = `${split}%`;
      range.setAttribute("aria-valuetext", `${split}% before, ${100 - split}% after`);
    };
    range.addEventListener("input", update);
    range.hidden = false;
    handle.hidden = false;
    hint.hidden = false;
    update();
  }

  for (const exhibit of document.querySelectorAll("[data-exhibit]")) {
    const switcher = exhibit.querySelector("[data-exhibit-switch]");
    if (!switcher) {
      continue;
    }
    const buttons = [...switcher.querySelectorAll("[data-variant-button]")];
    const panels = [...exhibit.querySelectorAll("[data-variant]")];
    const show = (key) => {
      for (const button of buttons) {
        button.setAttribute("aria-pressed", String(button.dataset.variantButton === key));
      }
      for (const panel of panels) {
        panel.hidden = panel.dataset.variant !== key;
      }
    };
    for (const button of buttons) {
      button.addEventListener("click", () => show(button.dataset.variantButton));
    }
    switcher.hidden = false;
    show(buttons[0].dataset.variantButton);
    // The hidden variants' renders wait until the first frame has loaded, then
    // load too, so the switch shows each variant at once.
    const images = [...exhibit.querySelectorAll("img")];
    const load = () => {
      for (const image of images) {
        image.loading = "eager";
      }
    };
    if (images[0].complete) {
      load();
    } else {
      images[0].addEventListener("load", load, { once: true });
    }
  }
})();
