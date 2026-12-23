/*
 * The reader's choice of theme: 'system', 'light' or 'dark'. The page loads this before the app
 * so a chosen theme is in force at the first paint; the About dialog changes it through
 * `window.theme`. With no choice `app.css` and the `theme-color` tags follow the device.
 */
(() => {
  const KEY = 'ord-theme';

  function apply(choice) {
    if (choice === 'system') delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = choice;
    for (const meta of document.querySelectorAll('meta[name="theme-color"][data-scheme]')) {
      const { scheme } = meta.dataset;
      if (choice === 'system') meta.media = `(prefers-color-scheme: ${scheme})`;
      else meta.media = scheme === choice ? 'all' : 'not all';
    }
  }

  function read() {
    try {
      const saved = localStorage.getItem(KEY);
      return saved === 'light' || saved === 'dark' ? saved : 'system';
    } catch {
      // Storage blocked: follow the device.
      return 'system';
    }
  }

  function choose(choice) {
    apply(choice);
    try {
      if (choice === 'system') localStorage.removeItem(KEY);
      else localStorage.setItem(KEY, choice);
    } catch {
      // The choice still holds until the page is closed.
    }
  }

  window.theme = { read, choose };
  apply(read());
})();
