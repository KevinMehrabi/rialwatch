(() => {
  if (!['rialwatch.com', 'www.rialwatch.com'].includes(location.hostname)) return;
  const id = '';
  if (!id) return;
  const key = 'rw-analytics';
  const dialog = document.getElementById('analytics-choice');
  const settings = document.getElementById('analytics-settings');
  let started = false;
  let choice;

  function start() {
    if (started) return;
    started = true;
    window['ga-disable-' + id] = false;
    window.dataLayer = window.dataLayer || [];
    function gtag() { window.dataLayer.push(arguments); }
    gtag('consent', 'default', {
      analytics_storage: 'granted', ad_storage: 'denied',
      ad_user_data: 'denied', ad_personalization: 'denied'
    });
    gtag('js', new Date());
    gtag('config', id, {
      allow_google_signals: false,
      allow_ad_personalization_signals: false,
      page_location: location.origin + location.pathname,
      page_referrer: document.referrer.split(/[?#]/)[0]
    });
    const script = document.createElement('script');
    script.async = true;
    script.src = 'https://www.googletagmanager.com/gtag/js?id=' + id;
    document.head.append(script);
  }

  function apply(value) {
    choice = value;
    for (const button of dialog.querySelectorAll('button')) {
      button.setAttribute('aria-pressed', String(button.value === choice));
    }
    if (choice === 'allow') start();
    else if (choice === 'deny' || started) {
      window['ga-disable-' + id] = true;
      for (const name of ['_ga', '_ga_' + id.slice(2)]) {
        document.cookie = name + '=; Max-Age=0; Path=/; Domain=rialwatch.com';
        document.cookie = name + '=; Max-Age=0; Path=/';
      }
      if (started) location.reload();
    }
  }

  settings.hidden = false;
  settings.onclick = () => {
    if (dialog.open) dialog.close();
    dialog.showModal();
  };
  dialog.addEventListener('click', event => {
    if (!event.target.matches('button')) return;
    const value = event.target.value;
    try { localStorage.setItem(key, value); } catch (_) { /* This page only. */ }
    dialog.close();
    apply(value);
  });
  window.addEventListener('storage', event => {
    if (event.key !== key && event.key !== null) return;
    dialog.close();
    apply(event.newValue);
  });
  try { choice = localStorage.getItem(key); } catch (_) { /* Ask on each page. */ }
  apply(choice);
  if (!choice) dialog.open = true;
})();
