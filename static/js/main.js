/**
 * main.js  — shared across all pages
 *
 * Handles the loading overlay for any form submission, and can be
 * extended with page-specific behaviour as needed.
 */
(function () {
  "use strict";

  const loadingScreen = document.getElementById("loading");

  /**
   * Show the loading overlay on any standard (non-AJAX) form submit,
   * unless the form has data-no-loading="true".
   * (The index page uses its own inline JS for the upload flow;
   *  this catches everything else, e.g. a separate quick-upload form.)
   */
  document.querySelectorAll("form:not([data-no-loading])").forEach(function (form) {
    form.addEventListener("submit", function () {
      if (loadingScreen) loadingScreen.classList.remove("d-none");
    });
  });

})();