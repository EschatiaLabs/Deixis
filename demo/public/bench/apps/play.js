/* Demo-only layer for the copied bench pages. Puts the locale strings (from the
   embedding app, or loaded here when the page is opened alone) into the
   DEIXIS_STRINGS object common.js captured, pins the theme when ?theme=
   is given, and with ?play=1 forwards clicks on deixis-id elements to the
   embedding app. */
(function () {
  var query = new URLSearchParams(location.search);
  var page = (location.pathname.match(/([^/]+)\.html$/) || [])[1] || "";
  var lang = query.get("lang") || "en";
  // Inside the demo the app hands the strings over, so no request can fail here.
  var given = null;
  try {
    given = parent !== window && parent.DEIXIS_BENCH_STRINGS && parent.DEIXIS_BENCH_STRINGS[page + ":" + lang];
  } catch (e) {}
  if (given) {
    Object.assign(window.DEIXIS_STRINGS, given);
    window.DEIXIS_LOCALE = lang;
  } else {
    var xhr = new XMLHttpRequest();
    xhr.open("GET", "../locales/" + lang + ".json", false);
    try {
      xhr.send(null);
      if (xhr.status === 200) {
        var strings = JSON.parse(xhr.responseText);
        Object.assign(window.DEIXIS_STRINGS, strings[page] || {});
        window.DEIXIS_LOCALE = lang;
      }
    } catch (e) {}
  }
  var theme = query.get("theme");
  // Keep the same strings object captured by common.js and each game's renderer.
  window.deixisSetLocale = function (nextLang, strings) {
    Object.assign(window.DEIXIS_STRINGS, strings);
    window.DEIXIS_LOCALE = nextLang;
    window.dispatchEvent(new Event("deixis-locale"));
  };
  if (theme) document.documentElement.setAttribute("data-theme", theme);
  if (query.get("play") !== "1") return;
  var style = document.createElement("style");
  style.textContent =
    '[data-role="button"], [data-role="cell"], [data-role="stick"], [data-role="row"] { cursor: pointer; }';
  document.head.appendChild(style);
  function forward(type) {
    return function (event) {
      var el = event.target && event.target.closest ? event.target.closest("[data-deixis-id]") : null;
      if (!el) return;
      if (type === "deixis-flag") event.preventDefault();
      parent.postMessage({ type: type, id: el.getAttribute("data-deixis-id") }, location.origin);
    };
  }
  document.addEventListener("click", forward("deixis-click"));
  document.addEventListener("contextmenu", forward("deixis-flag"));
})();
