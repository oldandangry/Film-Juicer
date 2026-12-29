// Landing page comparison divider, manual exhibit switches and the section
// being read in a chapter or the release notes. Without this script the
// comparison stays at its initial split, every exhibit variant is shown and
// the index marks no section.
"use strict";

(() => {
  for (const figure of document.querySelectorAll("[data-comparison]")) {
    const frame = figure.querySelector("[data-comparison-frame]");
    const range = figure.querySelector("[data-comparison-range]");
    const grip = figure.querySelector("[data-comparison-grip]");
    const before = figure.querySelector("[data-comparison-tag='before']");
    const after = figure.querySelector("[data-comparison-tag='after']");
    let split = Number(range.value);
    // Each label shows only while its own side of the divider holds all of it.
    const fitTags = () => {
      const line = (split / 100) * frame.clientWidth;
      before.classList.toggle("is-covered", before.offsetLeft + before.offsetWidth > line);
      after.classList.toggle("is-covered", after.offsetLeft < line);
    };
    const update = (next) => {
      split = Math.max(0, Math.min(100, next));
      frame.style.setProperty("--split", `${split}%`);
      const whole = Math.round(split);
      range.setAttribute("aria-valuetext", `${whole}% before, ${100 - whole}% after`);
      fitTags();
    };
    range.addEventListener("input", () => update(Number(range.value)));

    // The line can be taken anywhere along its height. The grip keeps its
    // distance from the pointer, so the divider does not jump when it is taken,
    // and the style sheet leaves vertical swipes on it to the page.
    let taken = null; // from the pointer to the divider, in pixels
    grip.addEventListener("pointerdown", (event) => {
      if (event.button === 0) {
        taken = (split / 100) * frame.clientWidth - event.clientX;
        grip.setPointerCapture(event.pointerId);
      }
    });
    grip.addEventListener("pointermove", (event) => {
      if (taken !== null) {
        update(((event.clientX + taken) / frame.clientWidth) * 100);
        range.value = split;
      }
    });
    grip.addEventListener("lostpointercapture", () => {
      taken = null;
    });
    // The arrow keys then carry on from where the drag ended. Browsers show the
    // focus ring for focus that a script gives, so it waits here for a key.
    grip.addEventListener("click", () => {
      range.dataset.dragged = "";
      range.focus({ preventScroll: true });
    });
    for (const type of ["keydown", "blur"]) {
      range.addEventListener(type, () => delete range.dataset.dragged);
    }

    const images = [frame.querySelector(".comparison-before"), frame.querySelector(".comparison-after")];
    const status = figure.querySelector("[data-comparison-status]");
    const syncPair = () => {
      const missing = [];
      for (const [index, tag] of [before, after].entries()) {
        const image = images[index];
        tag.hidden = !image.complete || !image.naturalWidth;
        if (image.complete && !image.naturalWidth) {
          missing.push(tag.dataset.comparisonTag);
        }
      }
      status.hidden = !missing.length;
      status.textContent = missing.length ? `Could not load the ${missing.join(" and ")} photograph${missing.length > 1 ? "s" : ""}.` : "";
      range.hidden = grip.hidden = before.hidden || after.hidden;
      update(Number(range.hidden ? range.defaultValue : range.value));
    };
    for (const image of images) {
      image.addEventListener("load", syncPair);
      image.addEventListener("error", syncPair);
    }
    syncPair();
    // The frame changes size with the window, and the labels when their font arrives.
    const sizes = new ResizeObserver(fitTags);
    for (const part of [frame, before, after]) {
      sizes.observe(part);
    }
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

  for (const index of document.querySelectorAll("[data-chapter-index], [data-release-index]")) {
    const links = [...index.querySelectorAll("a")];
    const headings = links.map((link) => document.getElementById(link.hash.slice(1)));
    // At the top of the release notes the latest version is current.
    const initial = index.hasAttribute("data-release-index") ? 0 : -1;
    // The section being read is the last one whose heading is above a line a
    // quarter down the window. Over the end of the page the line moves to the
    // window's bottom, so the last sections get their turn although the page
    // cannot scroll them any higher.
    const mark = () => {
      const page = document.documentElement;
      const height = page.clientHeight;
      const line = Math.max(height / 4, height - (page.scrollHeight - height - window.scrollY));
      const tops = headings.map((heading) => heading.getBoundingClientRect().top);
      // A section opened by its link is the one being read for as long as its
      // heading shows, even with a later heading above the line.
      const opened = headings.findIndex((heading, at) => heading.matches(":target") && tops[at] > -1 && tops[at] <= line);
      const current = opened < 0 ? Math.max(initial, tops.findLastIndex((top) => top <= line)) : opened;
      for (const [at, link] of links.entries()) {
        if (at === current) {
          link.setAttribute("aria-current", "location");
        } else {
          link.removeAttribute("aria-current");
        }
      }
    };
    window.addEventListener("scroll", mark, { passive: true });
    window.addEventListener("resize", mark);
    window.addEventListener("hashchange", mark);
    mark();
  }
})();
