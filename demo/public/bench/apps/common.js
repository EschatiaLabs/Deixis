/* Shared helpers for the Deixis in-page apps: icons, i18n and row fitting. */
window.DEIXIS = (function () {
  var S = window.DEIXIS_STRINGS || {};
  var ICONS = {
    search: '<circle cx="11" cy="11" r="6.5"/><path d="M16 16l4.5 4.5"/>',
    plus: '<path d="M12 5v14M5 12h14"/>',
    minus: '<path d="M5 12h14"/>',
    check: '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    close: '<path d="M6.5 6.5l11 11M17.5 6.5l-11 11"/>',
    menu: '<path d="M4 7h16M4 12h16M4 17h16"/>',
    dots: '<circle cx="5.5" cy="12" r="1.4" fill="currentColor" stroke="none"/><circle cx="12" cy="12" r="1.4" fill="currentColor" stroke="none"/><circle cx="18.5" cy="12" r="1.4" fill="currentColor" stroke="none"/>',
    left: '<path d="M14.5 6l-6 6 6 6"/>',
    right: '<path d="M9.5 6l6 6-6 6"/>',
    down: '<path d="M6 9.5l6 6 6-6"/>',
    up: '<path d="M6 14.5l6-6 6 6"/>',
    first: '<path d="M11.5 6l-6 6 6 6M18.5 6l-6 6 6 6"/>',
    last: '<path d="M5.5 6l6 6-6 6M12.5 6l6 6-6 6"/>',
    bell: '<path d="M6 16v-5a6 6 0 0 1 12 0v5l2 2H4z"/><path d="M10 20a2 2 0 0 0 4 0"/>',
    gear: '<circle cx="12" cy="12" r="3.5"/><path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M5.6 18.4l2.1-2.1M16.3 7.7l2.1-2.1"/>',
    refresh: '<path d="M19.5 12a7.5 7.5 0 1 1-2.2-5.3"/><path d="M19.5 3.5V8H15"/>',
    trash: '<path d="M4.5 7h15M9.5 7V4.5h5V7M6.5 7l1 12.5h9l1-12.5M10.5 11v5M13.5 11v5"/>',
    archive: '<rect x="3.5" y="4.5" width="17" height="4.5" rx="1"/><path d="M5.5 9v10.5h13V9M10 13h4"/>',
    star: '<path d="M12 3.5l2.6 5.4 5.9.8-4.3 4.1 1 5.9-5.2-2.8-5.2 2.8 1-5.9-4.3-4.1 5.9-.8z"/>',
    flag: '<path d="M5.5 20.5V4M5.5 4.5h11l-2.5 4 2.5 4h-11"/>',
    clock: '<circle cx="12" cy="12" r="8.5"/><path d="M12 7v5.5l3.5 2"/>',
    alert: '<path d="M12 4l-9 16h18z"/><path d="M12 10.5v4M12 17.5h.01"/>',
    move: '<path d="M12 3.5v17M3.5 12h17M8.5 7L12 3.5 15.5 7M8.5 17L12 20.5 15.5 17M7 8.5L3.5 12 7 15.5M17 8.5L20.5 12 17 15.5"/>',
    sort: '<path d="M7.5 4.5v15M4.5 16.5l3 3 3-3M16.5 19.5v-15M13.5 7.5l3-3 3 3"/>',
    info: '<circle cx="12" cy="12" r="8.5"/><path d="M12 11.5v5M12 8h.01"/>',
    user: '<circle cx="12" cy="8" r="4"/><path d="M4.5 20.5a7.5 7.5 0 0 1 15 0"/>',
    heart: '<path d="M12 20s-7.5-4.6-7.5-10A4 4 0 0 1 12 7.5 4 4 0 0 1 19.5 10c0 5.4-7.5 10-7.5 10z"/>',
    eye: '<path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z"/><circle cx="12" cy="12" r="3"/>',
    filter: '<path d="M3.5 5.5h17L14 13v6l-4 2v-8z"/>',
    grid: '<rect x="4" y="4" width="7" height="7" rx="1"/><rect x="13" y="4" width="7" height="7" rx="1"/><rect x="4" y="13" width="7" height="7" rx="1"/><rect x="13" y="13" width="7" height="7" rx="1"/>',
    list: '<path d="M9 6h11M9 12h11M9 18h11M4 6h1M4 12h1M4 18h1"/>',
    rows: '<rect x="4" y="4.5" width="16" height="5" rx="1"/><rect x="4" y="14.5" width="16" height="5" rx="1"/>',
    keyboard: '<rect x="3" y="6.5" width="18" height="11" rx="1.5"/><path d="M6.5 10h.01M10 10h.01M13.5 10h.01M17 10h.01M6.5 13.5h.01M17 13.5h.01M9.5 13.5h5"/>',
    moon: '<path d="M19.5 14.5A8 8 0 0 1 9.5 4.5a8 8 0 1 0 10 10z"/>',
    print: '<path d="M7 8.5v-4h10v4M7 17.5H4.5v-9h15v9H17"/><rect x="7" y="14.5" width="10" height="5"/>',
    share: '<circle cx="6" cy="12" r="2.2"/><circle cx="17.5" cy="5.5" r="2.2"/><circle cx="17.5" cy="18.5" r="2.2"/><path d="M8 11l7.5-4.3M8 13l7.5 4.3"/>',
    calendar: '<rect x="3.5" y="5" width="17" height="15.5" rx="1.5"/><path d="M3.5 10h17M8 3v4M16 3v4"/>',
    link: '<path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1.5 1.5M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1.5-1.5"/>',
    edit: '<path d="M4 20h4L19 9l-4-4L4 16zM13.5 6.5l4 4"/>',
    file: '<path d="M6 3.5h7l5 5v12H6zM13 3.5v5h5"/>',
    folder: '<path d="M3.5 6.5h6l2 2.5h9v10.5h-17z"/>',
    folderplus: '<path d="M3.5 6.5h6l2 2.5h9v10.5h-17z"/><path d="M12 12v5M9.5 14.5h5"/>',
    fileplus: '<path d="M6 3.5h7l5 5v12H6zM13 3.5v5h5M10 13h4M12 11v4"/>',
    collapse: '<path d="M6 8l6 5 6-5M6 13l6 5 6-5"/>',
    branch: '<circle cx="6.5" cy="5.5" r="2.2"/><circle cx="6.5" cy="18.5" r="2.2"/><circle cx="17.5" cy="7.5" r="2.2"/><path d="M6.5 7.7v8.6M17.5 9.7c0 4-4.5 5.3-8.8 5.8"/>',
    extensions: '<rect x="4" y="4" width="7" height="7" rx="1"/><rect x="13" y="4" width="7" height="7" rx="1"/><rect x="4" y="13" width="7" height="7" rx="1"/><path d="M16.5 13.5v6M13.5 16.5h6"/>',
    bug: '<path d="M8 8a4 4 0 0 1 8 0v7a4 4 0 0 1-8 0zM8 11H4.5M8 15H5M16 11h3.5M16 15h3M9 5L7 3M15 5l2-2"/>',
    play: '<path d="M7.5 4.5v15l11-7.5z"/>',
    terminal: '<rect x="3.5" y="4.5" width="17" height="15" rx="1.5"/><path d="M7 9.5l3.5 3-3.5 3M13 15.5h4"/>',
    monitor: '<rect x="3.5" y="4.5" width="17" height="12" rx="1.5"/><path d="M9 20h6M12 16.5V20"/>',
    save: '<path d="M4.5 4.5h12l3 3v12h-15z"/><path d="M8 4.5V9h7V4.5M8 19.5v-6h8v6"/>',
    undo: '<path d="M8.5 7L4 11.5 8.5 16"/><path d="M4 11.5h10.5a5 5 0 0 1 0 10H10"/>',
    redo: '<path d="M15.5 7L20 11.5 15.5 16"/><path d="M20 11.5H9.5a5 5 0 0 0 0 10H14"/>',
    copy: '<rect x="9" y="9" width="10.5" height="10.5" rx="1.5"/><path d="M15 9V5.5A1.5 1.5 0 0 0 13.5 4h-9A1.5 1.5 0 0 0 3 5.5v9A1.5 1.5 0 0 0 4.5 16H9"/>',
    zoomin: '<circle cx="11" cy="11" r="6.5"/><path d="M16 16l4.5 4.5M8.5 11h5M11 8.5v5"/>',
    zoomout: '<circle cx="11" cy="11" r="6.5"/><path d="M16 16l4.5 4.5M8.5 11h5"/>',
    bold: '<path d="M8 4.5h5a3.5 3.5 0 0 1 0 7H8zM8 11.5h6a3.5 3.5 0 0 1 0 7H8z"/>',
    italic: '<path d="M10 4.5h8M6 19.5h8M14 4.5l-4 15"/>',
    underline: '<path d="M6.5 4.5v6a5.5 5.5 0 0 0 11 0v-6M5 20h14"/>',
    strike: '<path d="M4 12h16M7 7.5a5 3.5 0 0 1 10 0M7 16.5a5 3.5 0 0 0 10 0"/>',
    wrap: '<path d="M4 6h16M4 11h16M4 16h9M17 13.5l3 2.5-3 2.5"/>',
    alignleft: '<path d="M4 6h16M4 10h10M4 14h16M4 18h10"/>',
    aligncenter: '<path d="M4 6h16M7 10h10M4 14h16M7 18h10"/>',
    alignright: '<path d="M4 6h16M10 10h10M4 14h16M10 18h10"/>',
    merge: '<rect x="4" y="5" width="16" height="14" rx="1.5"/><path d="M8 5v14M16 5v14M8 12h8"/>',
    percent: '<path d="M5.5 18.5l13-13"/><circle cx="7" cy="7" r="2.2"/><circle cx="17" cy="17" r="2.2"/>',
    currency: '<path d="M12 3.5v17M16.5 7a4.5 3 0 0 0-9 0c0 4 9 2 9 6a4.5 3 0 0 1-9 0"/>',
    table: '<rect x="3.5" y="5" width="17" height="14" rx="1"/><path d="M3.5 11.5h17M10 5v14M16 5v14"/>',
    chart: '<path d="M4 20h16M7 16v-5M12 16V6M17 16v-8"/>',
    image: '<rect x="3.5" y="5" width="17" height="14" rx="1.5"/><circle cx="9" cy="10" r="1.6"/><path d="M4.5 17l5-5 4 4 3-3 3 3"/>',
    function: '<path d="M14 5a3 3 0 0 0-3 3v8a3 3 0 0 1-3 3M6.5 10.5H14"/>',
    borders: '<rect x="4" y="4" width="16" height="16" rx="1"/><path d="M4 12h16M12 4v16"/>',
    clear: '<path d="M9 19.5l-5-5L14.5 4l5 5L12 16.5zM9 19.5h11M7 12.5l5 5"/>',
    fill: '<path d="M11.5 4.5L19 12l-6 6a2 2 0 0 1-2.8 0L5.5 13.3a2 2 0 0 1 0-2.8zM5 12.5h14"/>',
    color: '<path d="M5 19h14M7 16l5-11 5 11M8.5 12.5h7"/>',
    decup: '<path d="M12 4.5v15M8 8l4-3.5L16 8M7.5 20h.01"/>',
    decdown: '<path d="M12 19.5v-15M8 16l4 3.5 4-3.5M7.5 20h.01"/>',
    snow: '<path d="M12 3v18M4.2 7.5l15.6 9M4.2 16.5l15.6-9"/>',
    sum: '<path d="M5.5 5h13l-8 7 8 7h-13"/>',
    fullscreen: '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>',
    video: '<rect x="3.5" y="6.5" width="12" height="11" rx="1.5"/><path d="M15.5 11l5-3v8l-5-3"/>',
    split: '<rect x="3.5" y="4.5" width="17" height="15" rx="1.5"/><path d="M12 4.5v15"/>',
    tests: '<path d="M10 4.5v5.5l-5 8.5a1.5 1.5 0 0 0 1.3 2.2h11.4a1.5 1.5 0 0 0 1.3-2.2l-5-8.5V4.5M8.5 4.5h7M8 15h8"/>',
    corner: '<path d="M6 9l6 7 6-7z"/>'
  };
  function svg(name) {
    return '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">' + (ICONS[name] || "") + "</svg>";
  }
  function esc(value) {
    return String(value).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }
  function ibtn(id, label, icon, cls) {
    return '<button class="ibtn' + (cls ? " " + cls : "") + '" data-role="button" data-deixis-id="' + id + '" aria-label="' + esc(label) + '">' + svg(icon) + "</button>";
  }
  function tbtn(id, label, cls, role) {
    return '<button class="' + (cls || "btn") + '" data-role="' + (role || "button") + '" data-deixis-id="' + id + '">' + esc(label) + "</button>";
  }
  function fit(el, unit) {
    return Math.max(0, Math.floor((el.clientHeight + 0.5) / unit));
  }
  function translate() {
    document.documentElement.lang = window.DEIXIS_LOCALE || "en";
    document.querySelectorAll("[data-i18n]").forEach(function (el) {
      var key = el.getAttribute("data-i18n");
      if (S[key] != null) el.textContent = S[key];
    });
    document.querySelectorAll("[data-i18n-attr]").forEach(function (el) {
      el.getAttribute("data-i18n-attr").split(";").forEach(function (pair) {
        var parts = pair.split(":");
        if (parts.length === 2 && S[parts[1]] != null) el.setAttribute(parts[0].trim(), S[parts[1]]);
      });
    });
  }
  function apply() {
    translate();
    document.querySelectorAll("[data-icon]").forEach(function (el) {
      el.insertAdjacentHTML("afterbegin", svg(el.getAttribute("data-icon")));
    });
    document.body.dataset.deixisReady = "1";
  }
  // Static text is translated first so that build() measures the final layout,
  // after the local font of a ja, ko or zh locale has finished loading.
  var CJK_FONTS = { ja: "Noto Sans JP", ko: "Noto Sans KR", zh: "Noto Sans SC" };
  function start(build) {
    window.addEventListener("deixis-locale", function () {
      translate();
      if (build) build(S);
    });
    function init() {
      translate();
      var family = CJK_FONTS[String(window.DEIXIS_LOCALE || "").split("-")[0]];
      var loaded = family ? Promise.all([
        document.fonts.load('13px "' + family + '"'),
        document.fonts.load('700 13px "' + family + '"')
      ]) : null;
      (loaded || Promise.resolve()).catch(function () {}).then(function () {
        if (build) build(S);
        apply();
      });
    }
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", init);
    } else {
      init();
    }
  }
  return { S: S, esc: esc, ibtn: ibtn, tbtn: tbtn, svg: svg, fit: fit, apply: apply, start: start };
})();
