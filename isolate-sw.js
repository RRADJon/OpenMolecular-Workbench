/* Same-origin isolation opt-in for GitHub Pages; never proxies requests or caches data. */
self.addEventListener('install',e=>e.waitUntil(self.skipWaiting()));
self.addEventListener('activate',e=>e.waitUntil(self.clients.claim()));
self.addEventListener('fetch',e=>{
 const req=e.request;
 if(new URL(req.url).origin!==self.location.origin||req.cache==='only-if-cached'&&req.mode!=='same-origin'||req.method!=='GET')return;
 e.respondWith((async()=>{
  const res=await fetch(req);if(res.type==='opaque'||res.type==='opaqueredirect'||!res.body)return res;
  const headers=new Headers(res.headers);headers.set('Cross-Origin-Opener-Policy','same-origin');headers.set('Cross-Origin-Embedder-Policy','require-corp');headers.set('Cross-Origin-Resource-Policy','same-origin');
  return new Response(res.body,{status:res.status,statusText:res.statusText,headers});
 })());
});
