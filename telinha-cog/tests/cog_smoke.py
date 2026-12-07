"""Run the real Cog frontend against deterministic local test data."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
PORT = 18765
URL = f"http://127.0.0.1:{PORT}"
DRIVER = """
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
const find = selector => document.querySelector(selector);
async function waitFor(predicate) {
  for (let i = 0; i < 60; i++) {
    if (predicate()) return;
    await pause(100);
  }
  throw new Error(`Timeout: ${predicate}`);
}
const click = selector => {
  const button = find(selector);
  if (!button) throw new Error(`Missing control ${selector}`);
  button.click();
};
function typeOnKeyboard(value) {
  for (const key of value) {
    const button = find(`[data-skbtn="${key}"]`);
    for (const kind of ['pointerdown', 'pointerup'])
      button.dispatchEvent(new PointerEvent(kind, {bubbles: true, pointerType: 'touch', pointerId: 1}));
  }
}
async function run() {
  await waitFor(() => find('#speed').textContent !== '—');
  let rpm = find('#rpm').textContent, updates = 0;
  const observer = new MutationObserver(() => {
    const next = find('#rpm').textContent;
    if (next !== rpm) { rpm = next; updates++; }
  });
  observer.observe(find('#rpm'), {subtree: true, childList: true, characterData: true});
  await pause(1050);
  observer.disconnect();
  if (updates < 12) throw new Error(`Dash too slow: ${updates} visible updates in 1.05 seconds`);
  click('[data-screen="wifi"]');
  await waitFor(() => find('#wifi-connected').textContent === 'Demo Wi-Fi');
  if (!find('#local-ip').textContent.includes('192.0.2.42'))
    throw new Error('Local IPv4 was not visible before scanning');
  click('#scan');
  await waitFor(() => find('#networks button'));
  click('#networks button');
  await waitFor(() => find('[data-skbtn="a"]'));
  typeOnKeyboard("abc");
  if (find('#entry-text').value !== 'abc' || find('#entry-text').type !== 'password')
    throw new Error('Wi-Fi touch keyboard did not enter the password');
  find('#entry-form').requestSubmit();
  await waitFor(() => find('#wifi-status').textContent === 'Demo connection');

  click('[data-screen="map"]');
  await waitFor(() => find('#basemap .leaflet-map-pane'));
  click('#open-route');
  click('#find-address');
  typeOnKeyboard("sao");
  find('#entry-form').requestSubmit();
  await waitFor(() => find('#results button'));
  click('#results button');
  await waitFor(() => find('#basemap .map-pin.end'));
  click('#demo-route');
  await waitFor(() => find('#instruction').textContent === 'Siga em frente');
  if (!find('#basemap path[stroke="#177bc5"]')) throw new Error('Route line missing');
  await waitFor(() => !find('#map-provider').hidden);
  click('#map-provider');
  await waitFor(() => find('#google-layout iframe')?.src.includes('/maps/embed/v1/view'));
  if (!find('#street-map-layout').hidden) throw new Error('Street map remained visible in Google mode');
  const sandbox = find('#google-layout iframe').sandbox;
  if (!sandbox.contains('allow-scripts') || [...sandbox].some(flag =>
      flag.startsWith('allow-top-navigation') || flag.startsWith('allow-popups')))
    throw new Error('Google Maps can leave the kiosk');
  click('#google-route');
  await waitFor(() => find('#google-layout iframe')?.src.includes('/maps/embed/v1/directions'));
  click('#navigate');
  await waitFor(() => !find('#street-map-layout').hidden
    && find('#navigation-instruction').textContent === 'Siga em frente');
  if (find('#navigate').textContent !== 'End navigation') throw new Error('Navigation did not start');
  if (getComputedStyle(find('#basemap')).transform === 'none')
    throw new Error('Navigation did not tilt the map');
  const position = point => fetch('/smoke-gps', {method: 'POST', body: JSON.stringify(point)});
  await position([-23.558, -46.650]);
  await waitFor(() => find('#navigation-instruction').textContent === 'Destino'
    && /(?:m|km)$/.test(find('#navigation-distance').textContent));
  await position([-23.57, -46.66]);
  await waitFor(() => find('#navigation-instruction').textContent === 'Rerouted from GPS');
  await position([-23.5504, -46.6351]);
  await waitFor(() => find('#navigation-instruction').textContent === 'You’ve arrived.');
  if (getComputedStyle(find('#basemap')).transform !== 'none')
    throw new Error('Map did not return to the flat view on arrival');

  click('[data-screen="music"]');
  await waitFor(() => find('#music-connection').textContent === 'Demo phone · Audio connected');
  if (find('#playback-state').textContent !== 'Paused' || find('#track-elapsed').textContent !== '1:02'
      || find('#track-duration').textContent !== '3:28')
    throw new Error('Music did not display the paused track and timing');
  await pause(350);
  if (find('#track-elapsed').textContent !== '1:02') throw new Error('Paused time advanced');
  await waitFor(() => find('#speaker-percent').textContent === '40%' && !find('#speaker-level').disabled);
  find('#speaker-level').value = 55;
  find('#speaker-level').dispatchEvent(new Event('input', {bubbles: true}));
  find('#speaker-level').value = 57;
  find('#speaker-level').dispatchEvent(new Event('input', {bubbles: true}));
  await pause(1400);
  const speaker = await (await fetch('/api/speaker-volume')).json();
  if (speaker.level !== 57 || find('#speaker-percent').textContent !== '57%')
    throw new Error('Slider input did not persist through the next volume refresh');
  click('#speaker-mute');
  await waitFor(() => find('#speaker-mute').textContent === 'Unmute');
  click('#speaker-mute');
  await waitFor(() => find('#speaker-mute').textContent === 'Mute');
  click('[data-media="Play"]');
  await waitFor(() => find('#media-status').textContent === 'Demo control');
  click('[data-screen="phone"]');
  await waitFor(() => find('#devices button')?.textContent.includes('Audio connected'));
  await waitFor(() => find('#phone-connection').textContent === 'Demo phone · Audio connected');
  click('[data-screen="dash"]');
  await waitFor(() => find('#dash-status').textContent === 'Simulation');
  return updates;
}
run().then(updates => ({ok: true, updates}), error => ({ok: false, error: String(error) + " · " + find("#navigation-instruction")?.textContent}))
  .then(value => fetch('/smoke-result', {method: 'POST', body: JSON.stringify(value)}));
"""


def serve():
    import uvicorn
    from fastapi import FastAPI, Request, Response
    from fastapi.responses import HTMLResponse
    from backend.app import app, maps

    maps.search = lambda query: [{"label": "Praça da Sé", "point": [-23.551, -46.634]}] if query == "sao" else []
    maps.route = lambda origin, destination: {
        "kilometers": 5.9, "minutes": 16, "points": [origin, destination],
        "steps": [{"text": "Rerouted from GPS" if origin[0] == -23.57 else "Siga em frente", "start": 0},
                  {"text": "Destino", "start": 1}],
    }
    maps.tile = lambda *args: (404, b"", {})
    host = FastAPI()
    result = {}
    position = [-23.562, -46.657]

    @host.get("/api/gps")
    async def gps():
        return {"position": position, "status": "Demo GPS fix"}

    @host.post("/smoke-gps")
    async def set_gps(request: Request):
        nonlocal position
        position = await request.json()


    @host.get("/")
    async def index():
        page = (ROOT / "web/index.html").read_text()
        body = page.replace("</body>", '<script type="module" src="/smoke.js"></script></body>')
        return HTMLResponse(body, headers={"Content-Security-Policy":
            f"default-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self' ws://127.0.0.1:{PORT}"})

    @host.get("/smoke.js")
    async def javascript():
        return Response(DRIVER, media_type="application/javascript")

    @host.post("/smoke-result")
    async def complete(request: Request):
        result.update(await request.json())

    @host.get("/smoke-result")
    async def status():
        return result

    host.mount("/", app)
    uvicorn.run(host, host="127.0.0.1", port=PORT, ws="wsproto", access_log=False)


def run():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        api = subprocess.Popen([sys.executable, __file__, "--server"], cwd=ROOT,
                               env=dict(os.environ, TELINHA_COG_DEMO="1", TELINHA_GOOGLE_EMBED_KEY="fixture-key",
                                        PYTHONPATH=str(ROOT)))
        cog = None
        try:
            for _ in range(50):
                try:
                    with urlopen(URL + "/api/health", timeout=1):
                        break
                except OSError:
                    time.sleep(.2)
            else:
                raise RuntimeError("FastAPI did not start")
            env = dict(os.environ, XDG_RUNTIME_DIR=temp, XDG_CACHE_HOME=temp, XDG_DATA_HOME=temp)
            cog = subprocess.Popen(["dbus-run-session", "--", "cog", "-P", "headless",
                                    "--webprocess-failure=exit", URL], env=env,
                                   start_new_session=True)
            for _ in range(110):
                with urlopen(URL + "/smoke-result", timeout=2) as reply:
                    result = json.load(reply)
                if result:
                    if not result.get("ok"):
                        raise RuntimeError(result.get("error"))
                    print(f"Cog: {result['updates']} visible RPM updates in 1.05 seconds. "
                          "Wi-Fi keyboard, address search, 2.5D navigation, rerouting, media, and volume also passed.")
                    return
                if cog.poll() is not None:
                    raise RuntimeError(f"Cog exited with {cog.returncode}")
                time.sleep(.2)
            raise RuntimeError("Cog did not finish the smoke test")
        finally:
            if cog and cog.poll() is None:
                os.killpg(cog.pid, signal.SIGTERM)
                cog.wait(timeout=5)
            api.terminate()
            api.wait(timeout=5)


if __name__ == "__main__":
    serve() if "--server" in sys.argv else run()
