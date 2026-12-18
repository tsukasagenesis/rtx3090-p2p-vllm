"""Idle-offload proxy for vLLM (mistral5).

Public port (default [::]:8090) -> private vLLM (127.0.0.1:8091, started with --enable-sleep-mode
and VLLM_SERVER_DEV_MODE=1).

- After IDLE_SECONDS without model requests (and none in flight), puts vLLM to sleep at level 1:
  weights are copied to host RAM and GPU memory is released (the KV cache is discarded).
- A model request that arrives while asleep wakes vLLM first, then is forwarded.
- Only an allowlist of public API paths is forwarded. vLLM's dev endpoints (/sleep, /wake_up,
  /collective_rpc, ...) are never exposed on the public port.
- Only requests carrying the correct API key can wake the model. Health checks and model
  listing are answered without waking the GPUs.
"""

import asyncio
import hmac
import logging
import os
import time

import aiohttp
from aiohttp import web

UPSTREAM = os.environ.get("PROXY_UPSTREAM", "http://127.0.0.1:8091")
LISTEN_HOSTS = os.environ.get("PROXY_HOST", "0.0.0.0,::").split(",")  # asyncio makes "::" IPv6-only
LISTEN_PORT = int(os.environ.get("PROXY_PORT", "8090"))
IDLE_SECONDS = float(os.environ.get("IDLE_SECONDS", "180"))
SLEEP_LEVEL = os.environ.get("SLEEP_LEVEL", "1")
API_KEY = os.environ["VLLM_API_KEY"]

# Paths that never wake the model and do not count as activity.
PASSIVE = {"/health", "/ping", "/version", "/v1/models", "/metrics"}
# Paths that need the engine: wake it if asleep, and count as activity.
ACTIVE_PREFIXES = ("/v1/", "/tokenize", "/detokenize", "/pooling", "/classify",
                   "/score", "/rerank", "/invocations")
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
       "trailers", "transfer-encoding", "upgrade", "host", "content-length"}

log = logging.getLogger("idle-proxy")


class State:
    def __init__(self):
        self.asleep = False
        self.in_flight = 0
        self.last_activity = time.monotonic()
        self.lock = asyncio.Lock()  # serializes sleep/wake transitions
        self.session: aiohttp.ClientSession | None = None

    def auth_ok(self, request: web.Request) -> bool:
        got = request.headers.get("Authorization", "")
        return hmac.compare_digest(got.encode(), f"Bearer {API_KEY}".encode())

    async def _dev(self, path: str) -> int:
        async with self.session.post(UPSTREAM + path,
                                     headers={"Authorization": f"Bearer {API_KEY}"}) as r:
            await r.read()
            return r.status

    async def ensure_awake(self):
        async with self.lock:
            if not self.asleep:
                return
            t = time.monotonic()
            status = await self._dev("/wake_up")
            if status != 200:
                raise web.HTTPServiceUnavailable(text="model wake-up failed")
            self.asleep = False
            log.info("woke up in %.1fs", time.monotonic() - t)

    async def maybe_sleep(self):
        async with self.lock:
            idle = time.monotonic() - self.last_activity
            if self.asleep or self.in_flight or idle < IDLE_SECONDS:
                return
            t = time.monotonic()
            status = await self._dev(f"/sleep?level={SLEEP_LEVEL}")
            if status == 200:
                self.asleep = True
                log.info("idle %.0fs: asleep (level %s) in %.1fs", idle, SLEEP_LEVEL,
                         time.monotonic() - t)
            else:
                log.warning("sleep request failed: HTTP %s", status)

    async def sync_from_upstream(self):
        """Learn the real state at start-up (the proxy may restart while vLLM sleeps)."""
        try:
            async with self.session.get(UPSTREAM + "/is_sleeping",
                                        headers={"Authorization": f"Bearer {API_KEY}"}) as r:
                if r.status == 200:
                    self.asleep = bool((await r.json()).get("is_sleeping"))
        except aiohttp.ClientError:
            pass


st = State()


async def idle_loop(app):
    async def run():
        while True:
            await asyncio.sleep(10)
            try:
                await st.maybe_sleep()
            except Exception as e:  # keep the loop alive
                log.warning("idle check failed: %s", e)
    task = asyncio.create_task(run())
    yield
    task.cancel()


async def lifecycle(app):
    st.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=10))
    await st.sync_from_upstream()
    log.info("upstream %s, idle %.0fs, state %s", UPSTREAM, IDLE_SECONDS,
             "asleep" if st.asleep else "awake")
    yield
    await st.session.close()


async def status(request):
    return web.json_response({"asleep": st.asleep, "in_flight": st.in_flight,
                              "idle_seconds": round(time.monotonic() - st.last_activity),
                              "sleep_after_seconds": IDLE_SECONDS})


async def proxy(request: web.Request):
    path = request.path
    if path == "/health" and st.asleep:
        return web.Response(text="")  # server is fine, just asleep
    active = path.startswith(ACTIVE_PREFIXES) and path != "/v1/models"
    if path not in PASSIVE and not active:
        raise web.HTTPNotFound()
    if active:
        if not st.auth_ok(request):
            raise web.HTTPUnauthorized(text='{"error":"Unauthorized"}',
                                       content_type="application/json")
        st.in_flight += 1
        st.last_activity = time.monotonic()
    try:
        if active:
            await st.ensure_awake()
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
        body = await request.read()
        async with st.session.request(request.method, UPSTREAM + request.path_qs,
                                      headers=headers, data=body) as up:
            if active:
                log.info("%s %s %s -> %s ua=%r", request.remote, request.method, path, up.status,
                         request.headers.get("User-Agent", "")[:80])
                if up.status >= 400:  # error bodies are short and safe to log; helps spot broken clients
                    err = await up.read()
                    log.info("  error body: %s | request keys: %s", err[:300].decode(errors="replace"),
                             sorted(json_keys(body)))
                    return web.Response(status=up.status, body=err, headers={
                        k: v for k, v in up.headers.items() if k.lower() not in HOP})
            resp = web.StreamResponse(status=up.status, headers={
                k: v for k, v in up.headers.items() if k.lower() not in HOP})
            await resp.prepare(request)
            async for chunk in up.content.iter_any():
                await resp.write(chunk)
            await resp.write_eof()
            return resp
    except aiohttp.ClientConnectionError:
        raise web.HTTPBadGateway(text="model server not reachable (starting?)")
    finally:
        if active:
            st.in_flight -= 1
            st.last_activity = time.monotonic()


def json_keys(body: bytes):
    try:
        import json
        d = json.loads(body)
        return list(d.keys()) if isinstance(d, dict) else []
    except Exception:
        return ["<not json>"]


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    app = web.Application(client_max_size=256 * 1024 * 1024)
    app.cleanup_ctx.append(lifecycle)
    app.cleanup_ctx.append(idle_loop)
    app.router.add_get("/proxy/status", status)
    app.router.add_route("*", "/{tail:.*}", proxy)
    web.run_app(app, host=LISTEN_HOSTS, port=LISTEN_PORT, access_log=None)


if __name__ == "__main__":
    main()
