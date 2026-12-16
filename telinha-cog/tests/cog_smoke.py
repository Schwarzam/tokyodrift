"""Run the real Cog frontend against deterministic local test data."""
import base64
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
  throw new Error(`Timeout: ${predicate} · ${find('#entry-status')?.textContent}`);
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
  if (location.pathname === '/simulation.html') {
    const center = () => find('#center iframe').contentDocument;
    const driver = () => find('#driver iframe').contentDocument;
    const canvas = () => driver()?.querySelector('main div')?.shadowRoot?.querySelector('canvas');
    await waitFor(() => center()?.querySelector('#dash-controls') && canvas());
    center().querySelector('#dash-controls').click();
    for (const key of ['orbit', 'track', 's2000']) {
      const old = canvas();
      const select = () => center().querySelector('[data-layout="' + key + '"]');
      await waitFor(() => select() && !select().disabled);
      select().click();
      await waitFor(() => select().getAttribute('aria-pressed') === 'true' && canvas() && canvas() !== old);
      if (!driver().querySelector('#error').hidden || canvas().width !== 1280)
        throw new Error("Driver render failed for " + key);
    }
    return 0;
  }
  if (location.search === '?display=center') {
    await waitFor(() => find('#home .shortcuts button'));
    if (find('#basemap .leaflet-pane')) throw new Error('Map started on Home');
    click('#dash-controls');
    await waitFor(() => find('[data-layout="track"]'));
    if (find('#speed')) throw new Error('Center should only show controls');
    click('[data-layout="track"]');
    await waitFor(() => find('[data-layout="track"][aria-pressed="true"]'));
    const frame = await (await fetch('/api/telemetry')).json();
    if (frame.layout.name !== 'Track') throw new Error('Driver layout did not change');
    click('#record-run');
    await waitFor(() => find('#record-run').textContent.includes('Stop'));
    click('button.mark');
    await waitFor(() => find('#home'));
    await pause(450);
    click('[data-screen="dash"]');
    await waitFor(() => find('#record-run')?.textContent.includes('Stop'));
    click('#record-run');
    await waitFor(() => find('.run-plot'));
    const channel = find('[aria-label="Plot channel"]');
    channel.value = 'rpm';
    channel.dispatchEvent(new Event('change'));
    await waitFor(() => find('.run-plot').getAttribute('aria-label').includes('RPM'));
    click('[data-layout="s2000"]');
    await waitFor(() => find('[data-layout="s2000"][aria-pressed="true"]'));
    click('button.mark');
    await waitFor(() => find('#home'));
    click('#home .shortcuts button');
    await waitFor(() => find('#basemap .leaflet-pane'));
    click('button.mark');
    await waitFor(() => find('#home'));
    click('[data-screen="wifi"]');
    await waitFor(() => !find('#wifi').hidden);
    return 0;
  }
  await waitFor(() => find('#speed').textContent !== '—');
  await waitFor(() => parseFloat(find('#rpm-fill').style.transform.split('scaleX(')[1]) > 0);
  await waitFor(() => find("#analog_temp").textContent !== "—" && find("#digital_temp").textContent !== "—");
  if (document.querySelectorAll("#dash [data-lamp]").length !== 6) throw new Error("Missing dash lamps");
  let rpm = find('#rpm').textContent, updates = 0;
  const observer = new MutationObserver(() => {
    const next = find('#rpm').textContent;
    if (next !== rpm) { rpm = next; updates++; }
  });
  observer.observe(find('#rpm'), {subtree: true, childList: true, characterData: true});
  await pause(1050);
  observer.disconnect();
  if (updates < 12) throw new Error(`Dash too slow: ${updates} visible updates in 1.05 seconds`);
  const wifiTab = find('[data-screen="wifi"]');
  let tapAnimation = false;
  const tapObserver = new MutationObserver(records => {
    tapAnimation ||= records.some(record => record.oldValue?.includes('--tap-scale: 0.'));
  });
  tapObserver.observe(wifiTab, {attributes: true, attributeFilter: ['style'], attributeOldValue: true});
  click('[data-screen="wifi"]');
  if (!matchMedia('(prefers-reduced-motion: reduce)').matches)
    await waitFor(() => tapAnimation);
  tapObserver.disconnect();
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
  const keyboardTop = find('.simple-keyboard').getBoundingClientRect().top;
  typeOnKeyboard("sao");
  await waitFor(() => find('#results button'));
  if (find('.simple-keyboard').getBoundingClientRect().top !== keyboardTop)
    throw new Error('Address suggestions moved the keyboard');
  click('#results button');
  await waitFor(() => find('#basemap .map-pin.end'));
  click('#save-destination');
  typeOnKeyboard("work");
  find('#entry-form').requestSubmit();
  await waitFor(() => find('#route-status').textContent === 'work saved');
  click('#map-menu summary');
  click('#open-places');
  await waitFor(() => find('#places-list button'));
  click('#places-list button');
  if (find('#route-status').textContent !== 'work · Praça da Sé')
    throw new Error('Saved place did not set the destination');
  click('#map-menu summary');
  click('#home-destination');
  typeOnKeyboard("sao");
  await waitFor(() => find('#results button'));
  click('#results button');
  await waitFor(() => find('#home-destination').textContent === 'Home');
  const places = await (await fetch('/api/map/places')).json();
  if (!places.some(place => place.name === 'Home' && place.label === 'Praça da Sé'))
    throw new Error('Home was not saved');
  click('#map-menu summary');
  click('#home-destination');
  if (find('#route-status').textContent !== 'Home · Praça da Sé')
    throw new Error('Home did not set the destination');
  click('#demo-route');
  await waitFor(() => find('#instruction').textContent === 'Siga em frente');
  if (!find('#basemap path[stroke="#1565dc"]')) throw new Error('Route line missing');
  click('#navigate');
  await waitFor(() => !find('#street-map-layout').hidden
    && find('#navigation-instruction').textContent === 'Siga em frente');
  if (find('#end-navigation').hidden) throw new Error('Navigation did not start');
  function checkCentered() {
    const map = find('.map-viewport').getBoundingClientRect();
    const marker = find('.gps-position').getBoundingClientRect();
    if (Math.abs(marker.x + marker.width / 2 - map.x - map.width / 2) > 4
        || Math.abs(marker.y + marker.height / 2 - map.y - map.height / 2) > 4)
      throw new Error('GPS marker is not centered during navigation');
  }
  checkCentered();
  if (getComputedStyle(find('#basemap')).transform === 'none')
    throw new Error('Navigation did not tilt the map');
  const position = point => fetch('/smoke-gps', {method: 'POST', body: JSON.stringify(point)});
  await position([-23.558, -46.650]);
  await waitFor(() => find('#navigation-instruction').textContent === 'Destino'
    && /(?:m|km)$/.test(find('#navigation-distance').textContent));
  checkCentered();
  await position([-23.57, -46.66]);
  await waitFor(() => find('#navigation-instruction').textContent === 'Rerouted from GPS');
  await position([-23.5504, -46.6351]);
  await waitFor(() => find('#navigation-instruction').textContent === 'You’ve arrived.');
  if (getComputedStyle(find('#basemap')).transform !== 'none')
    throw new Error('Map did not return to the flat view on arrival');
  click('#map-menu summary');
  click('#traffic-toggle');
  await waitFor(() => find('#traffic-status').textContent === 'HERE traffic'
    && !find('#traffic-credit').hidden);
  if (find('#traffic-toggle').getAttribute('aria-pressed') !== 'true')
    throw new Error('Traffic toggle did not report its active state');
  click('#map-menu summary');
  click('#traffic-toggle');
  if (!find('#traffic-status').hidden || !find('#traffic-credit').hidden)
    throw new Error('Traffic status and credit remained visible after switching traffic off');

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
  const playback = playing => fetch('/smoke-playback', {method: 'POST', body: JSON.stringify(playing)});
  const orbit = find('.record-orbit');
  const bars = find('.playback-bars i');
  if (bars.getBoundingClientRect().height <= 0) throw new Error('Playback bars are invisible');
  await playback(true);
  await waitFor(() => find('#playback-state').textContent === 'Playing');
  if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
    const before = getComputedStyle(orbit).transform;
    const barBefore = getComputedStyle(bars).transform;
    await waitFor(() => getComputedStyle(orbit).transform !== before
      && getComputedStyle(bars).transform !== barBefore);
  }
  await playback(false);
  await waitFor(() => find('#playback-state').textContent === 'Paused');
  const pausedOrbit = getComputedStyle(orbit).transform;
  await pause(200);
  if (getComputedStyle(orbit).transform !== pausedOrbit)
    throw new Error('Playback animation continued while paused');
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
    from backend.app import app, bluetooth_state, maps

    maps.search = lambda query: [{"label": "Praça da Sé", "point": [-23.551, -46.634]}] if query == "sao" else []
    maps.route = lambda origin, destination: {
        "kilometers": 5.9, "minutes": 16, "points": [origin, destination],
        "steps": [{"text": "Rerouted from GPS" if origin[0] == -23.57 else "Siga em frente", "start": 0},
                  {"text": "Destino", "start": 1}],
    }
    maps.tile = lambda *args: (404, b"", {})
    maps.HERE_KEY = "traffic-fixture"
    png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jM1sAAAAASUVORK5CYII=")
    maps.traffic_tile = lambda *args: png
    host = FastAPI()
    result = {}
    position = [-23.562, -46.657]
    playing = False

    @host.get("/api/bluetooth")
    async def bluetooth():
        state = await bluetooth_state()
        if playing:
            state["connection"]["playback"] = "playing"
        return state

    @host.post("/smoke-playback")
    async def set_playback(request: Request):
        nonlocal playing
        playing = await request.json()

    @host.get("/api/gps")
    async def gps():
        return {"position": position, "status": "Demo GPS fix"}

    @host.post("/smoke-gps")
    async def set_gps(request: Request):
        nonlocal position
        position = await request.json()


    @host.get("/simulation.html")
    @host.get("/")
    async def index(request: Request):
        if "--simulation" in sys.argv and request.url.path == "/":
            return HTMLResponse((ROOT / "web/index.html").read_text())
        page = (ROOT / "web" / (request.url.path.strip("/") or "index.html")).read_text()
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
        api = subprocess.Popen([sys.executable, __file__, "--server", *sys.argv[1:]], cwd=ROOT,
                               env=dict(os.environ, TELINHA_COG_DEMO="1",
                                        STATE_DIRECTORY=temp, PYTHONPATH=str(ROOT)))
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
            page = "/simulation.html" if "--simulation" in sys.argv else "?display=center" if "--center" in sys.argv else ""
            cog = subprocess.Popen(["dbus-run-session", "--", "cog", "-P", "headless",
                                    "--webprocess-failure=exit", URL + page], env=env,
                                   start_new_session=True)
            for _ in range(110):
                with urlopen(URL + "/smoke-result", timeout=2) as reply:
                    result = json.load(reply)
                if result:
                    if not result.get("ok"):
                        raise RuntimeError(result.get("error"))
                    if "--simulation" in sys.argv:
                        print("Dual simulator switched between Orbit, Track and S2000.")
                        return
                    if "--center" in sys.argv:
                        print("Center home, driver layouts, run recording and plots, deferred Maps, return home and Wi-Fi passed.")
                        return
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
