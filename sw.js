// Guarda o app e o banco de cartas no celular para funcionar sem internet.
const CACHE = "leitor-mtg-v12";
self.addEventListener("install", e => { self.skipWaiting(); });
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim()));
});
self.addEventListener("fetch", e => {
  const req = e.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.hostname === "api.scryfall.com") return; // sempre da internet
  if (url.pathname.includes("/dados/arte/")) return; // pacote de arte: o app guarda à parte
  if (url.origin !== self.location.origin && url.hostname !== "cdn.jsdelivr.net") return; // modelo de IA etc.: o próprio leitor guarda
  const sameOrigin = url.origin === self.location.origin;
  const isData = sameOrigin && url.pathname.includes("/dados/");
  const isPage = req.mode === "navigate" || (sameOrigin && !isData);
  if (isPage || isData) {
    // primeiro a internet (para pegar atualizações), senão a cópia guardada
    e.respondWith(fetch(req, { cache: "no-cache" }).then(r => { const c = r.clone(); caches.open(CACHE).then(k => k.put(req, c)); return r; })
      .catch(() => caches.match(req)));
  } else {
    // bibliotecas e o leitor de texto: a cópia guardada primeiro
    e.respondWith(caches.match(req).then(hit => hit || fetch(req, { cache: "no-cache" }).then(r => { const c = r.clone(); caches.open(CACHE).then(k => k.put(req, c)); return r; })));
  }
});
