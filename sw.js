// Offline support. Pages load network-first so updates arrive at once; the model and icons are cache-first.
const CACHE = 'digits-v4';
const LIB = 'https://cdn.jsdelivr.net/npm/simple-liquid-glass@6.0.0/';
const FILES = ['./', 'index.html', 'manifest.webmanifest', 'model/meta.json', 'model/stats.json',
  'model/X.png', 'model/alpha.png', 'model/tests.png', 'icons/app-icon-180.png', 'icons/app-icon-192.png', 'icons/app-icon-512.png'];
self.addEventListener('install', e => { e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES)).then(() => self.skipWaiting())); });
self.addEventListener('activate', e => { e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim())); });
self.addEventListener('fetch', e => {
  const req = e.request, url = new URL(req.url);
  if (req.method !== 'GET') return;
  if (url.href.startsWith(LIB)) { e.respondWith(caches.match(req).then(hit => hit || fetch(req).then(res => { if (res.ok) { const c = res.clone(); caches.open(CACHE).then(k => k.put(req, c)); } return res; }))); return; }
  if (url.origin !== location.origin) return;
  const fresh = req.mode === 'navigate' || /\.(html|webmanifest|json)$/.test(url.pathname) || url.pathname.endsWith('/');
  const save = res => { if (res.ok) { const copy = res.clone(); caches.open(CACHE).then(c => c.put(req, copy)); } return res; };
  e.respondWith(fresh
    ? fetch(req).then(save).catch(() => caches.match(req, { ignoreSearch: true }))
    : caches.match(req, { ignoreSearch: true }).then(hit => hit || fetch(req).then(save)));
});
