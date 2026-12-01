// This script is bundled with both Streamlit surfaces. Only the server can
// read the login cookie. The value compared here is a public view revision.
function browserSession(view) {
  const win = window;
  if (win.__vietlaborBrowserSession) {
    win.__vietlaborBrowserSession.setView(view);
    return win.__vietlaborBrowserSession;
  }
  const endpoint = new URL('./_vietlabor/session', win.location.href);
  const channel = typeof BroadcastChannel === 'function' ? new BroadcastChannel('vietlabor-account') : null;
  let current = view;
  let changing = false;
  let leaving = false;
  const clearDrafts = () => {
    try {
      for (const key of Object.keys(sessionStorage)) {
        if (key.startsWith('vietlaborai-draft:')) sessionStorage.removeItem(key);
      }
    } catch (_) {}
  };
  const reloadAccount = () => {
    if (leaving) return;
    leaving = true;
    document.documentElement.style.visibility = 'hidden';
    clearDrafts();
    const url = new URL(win.location.href);
    url.searchParams.delete('chat');
    url.searchParams.delete('portal');
    url.searchParams.delete('portal_id');
    win.history.replaceState(null, '', url);
    win.location.reload();
  };
  const check = async () => {
    if (leaving || changing) return;
    const checkedView = current;
    try {
      const response = await fetch(endpoint, {credentials:'same-origin', cache:'no-store'});
      if (!response.ok) return;
      const result = await response.json();
      if (changing || leaving || checkedView !== current) return;
      if (result.view !== current) reloadAccount();
      else document.documentElement.style.visibility = '';
    } catch (_) {}
  };
  if (channel) channel.onmessage = event => {
    if (event.data !== current) reloadAccount();
  };
  win.addEventListener('focus', check);
  win.addEventListener('pageshow', event => { if (event.persisted) check(); });
  win.addEventListener('pagehide', () => {
    if (current) document.documentElement.style.visibility = 'hidden';
  });
  document.addEventListener('visibilitychange', () => { if (!document.hidden) check(); });
  win.setInterval(() => { if (current && !document.hidden) check(); }, 15000);
  const api = {
    setView(next) {
      if (current !== next) {
        current = next;
        clearDrafts();
        channel?.postMessage(next);
      }
    },
    async submit(action, fields = {}) {
      if (changing || leaving) return;
      changing = true;
      try {
        const response = await fetch(endpoint, {
          method:'POST', credentials:'same-origin', cache:'no-store',
          headers:{'Content-Type':'application/json'},
          body:JSON.stringify({action, view:current, ...fields}),
        });
        const result = await response.json();
        if (response.status === 409) { reloadAccount(); return; }
        if (!response.ok) throw new Error(result.error || 'Chưa thể xác thực tài khoản. Vui lòng thử lại.');
        channel?.postMessage(result.view);
        reloadAccount();
      } finally { changing = false; }
    },
  };
  win.__vietlaborBrowserSession = api;
  check();
  return api;
}
