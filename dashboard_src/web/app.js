import { api } from "./api.js";
import { animate, createAnimatable, stagger } from "/vendor/animejs/anime.esm.min.js";
import { mountDashboard } from "./shell.js";

const byId = id => document.getElementById(id);
const text = (id, value) => {
  const element = byId(id);
  const next = String(value ?? "");
  if (element.textContent !== next) element.textContent = next;
};
const bind = (id, action) => byId(id).addEventListener("click", action);
const kiosk = new URLSearchParams(location.search).has("display");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const reveals = new WeakMap();
const presses = new WeakMap();

function reveal(element, offset = 0, delay = 0, opacity = 0.55) {
  reveals.get(element)?.revert();
  if (kiosk || reducedMotion.matches) return;
  reveals.set(element, animate(element, {
    opacity: [opacity, 1],
    ...(offset && {translateY: [offset, 0]}),
    delay,
    duration: 240,
    ease: "outCubic",
    onComplete: () => {
      element.style.removeProperty("opacity");
      if (offset) element.style.removeProperty("transform");
      reveals.delete(element);
    }
  }));
}

const pageTargets = {
  dash: ".readouts, .auxiliary",
  music: "header, .now-playing, .music-footer",
  phone: "header, .controls",
  wifi: "header, .network-overview article, #scan"
};

function revealPage(id) {
  if (kiosk) return;
  const icon = document.querySelector(`[data-screen="${id}"] span`);
  reveal(icon, 4);
  const page = byId(id);
  if (id === "dash" && !reducedMotion.matches) {
    const numbers = page.querySelectorAll(".tach-number");
    numbers.forEach((number, index) => reveal(number, 0, index * 38, 0.2));
  }
  if (id === "map") {
    if (!page.classList.contains("is-navigating")) {
      reveal(byId("open-route"), 7);
      reveal(byId("locate"), 7, 25);
      reveal(page.querySelector("#map-menu summary"), -7, 50);
    }
    return;
  }
  revealGroup(Array.from(page.querySelectorAll(pageTargets[id])), 13);
}

function revealGroup(elements, offset) {
  const delay = stagger(42);
  elements.forEach((element, index) => reveal(element, offset, delay(element, index, elements)));
}

function revealRows(id) {
  revealGroup(Array.from(byId(id).children).slice(0, 5), 9);
}

document.addEventListener("click", event => {
  const control = event.target.closest("button, summary");
  if (!control || control.disabled || (kiosk || reducedMotion.matches) || !control.getClientRects().length) return;
  presses.get(control)?.revert();
  control.style.setProperty("--tap-scale", "0.98");
  presses.set(control, animate(control, {
    "--tap-scale": [
      {to: 0.92, duration: 65, ease: "outQuad"},
      {to: 1, duration: 180, ease: "outBack"}
    ],
    onComplete: () => {
      control.style.removeProperty("--tap-scale");
      presses.delete(control);
    }
  }));
}, {capture: true});

function item(label, action, disabled = false) {
  const button = document.createElement("button");
  button.textContent = label;
  button.disabled = disabled;
  button.addEventListener("click", action);
  return button;
}

const display = new URLSearchParams(location.search).get("display");
document.documentElement.dataset.display = display || "single";
let screen = display === "center" ? "home" : "dash";
let polling = false;
let nextVolumeRead = 0;
let mapStart = [20, 0, 2];

mountDashboard(next => {
  screen = next;
  if (screen === "music") nextVolumeRead = 0;
  syncMusicMotion();
  if (screen === "map") showMap();
  revealPage(screen);
  if (screen === "phone") refreshDevices();
  if (screen === "wifi") refreshNetwork();
  stopDash();
  connectDash();
  poll();
}, screen);
revealPage(screen);

let dashSocket, retryDash, renderHandle, heartbeat, pendingFrame;
const instruments = Object.entries({
  rpm: [0, 8000], analog_temp: [40, 135], digital_temp: [40, 135], throttle: [0, 100], fuel: [0, 100]
}).map(([field, [min, max]]) => ({
  field, min, max, fraction: 0,
  meter: kiosk ? {scaleX: value => { byId(field + "-fill").style.transform = "scaleX(" + value + ")"; }} : createAnimatable(byId(`${field}-fill`), {scaleX: 160, ease: "outQuad"})
}));

const dashLamps = document.querySelectorAll("#dash [data-lamp]");

function renderDash(frame) {
  const reading = frame?.reading;
  for (const lamp of dashLamps) {
    const key = lamp.dataset.lamp;
    const enabled = reading?.[key] === true;
    lamp.classList.toggle("lit", enabled && (!key.endsWith("_turn") || reading.turn_lit !== false));
  }
  text("speed", Number.isFinite(reading?.speed) ? Math.round(reading.speed) : "—");
  for (const instrument of instruments) {
    const {field, min, max, meter} = instrument;
    const value = reading?.[field] ?? (field.endsWith("_temp") ? reading?.coolant : undefined);
    text(field, value ?? "—");
    const available = Number.isFinite(value);
    const fraction = available ? Math.max(0, Math.min(1, (value - min) / (max - min))) : 0;
    if (fraction !== instrument.fraction) {
      instrument.fraction = fraction;
      meter.scaleX(fraction, available && !kiosk && !reducedMotion.matches ? 160 : 0);
    }
  }
  text("dash-status", !frame ? "Connecting" : !reading ? "Dash data unavailable"
    : frame.simulation ? "Simulation" : "Live dash data");
}

function stopDash() {
  clearTimeout(retryDash);
  clearTimeout(heartbeat);
  if (kiosk) clearTimeout(renderHandle);
  else cancelAnimationFrame(renderHandle);
  renderHandle = null;
  pendingFrame = null;
  const socket = dashSocket;
  dashSocket = null;
  if (socket) socket.close();
}

function connectDash() {
  if (display === "center" || document.hidden || dashSocket || screen !== "dash") return;
  clearTimeout(retryDash);
  renderDash(null);
  const scheme = location.protocol === "https:" ? "wss:" : "ws:";
  const socket = new WebSocket(scheme + "//" + location.host + "/ws/telemetry");
  dashSocket = socket;
  const resetTimeout = () => {
    clearTimeout(heartbeat);
    heartbeat = setTimeout(() => socket.close(), 3000);
  };
  resetTimeout();

  socket.onmessage = event => {
    if (socket !== dashSocket) return;
    resetTimeout();
    pendingFrame = JSON.parse(event.data);
    if (renderHandle === null || renderHandle === undefined)
      renderHandle = (kiosk ? callback => setTimeout(callback, 125) : requestAnimationFrame)(() => {
        renderHandle = null;
        if (pendingFrame) renderDash(pendingFrame);
      });
  };
  socket.onclose = () => {
    if (socket !== dashSocket) return;
    stopDash();
    renderDash(null);
    text("dash-status", "Reconnecting…");
    retryDash = setTimeout(connectDash, 1000);
  };
}

document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopDash();
  else connectDash();
  syncMusicMotion();
});

const entry = byId("entry");
const entryText = byId("entry-text");
let entryAction, entryInput;
let keyboard;

function showKeyboard(title, mode, action, onInput) {
  entry.classList.toggle("has-suggestions", Boolean(onInput));
  text("entry-title", title);
  text("entry-submit", mode === "password" ? "Connect" : mode === "name" ? "Save" : "Search");
  text("entry-status", "");
  byId("results").replaceChildren();
  byId("address-kind").hidden = mode !== "address";
  entryText.type = mode === "password" ? "password" : "text";
  const label = {password: "Wi-Fi password", name: "Place name", address: "Street or address"}[mode];
  entryText.setAttribute("aria-label", label);
  entryText.placeholder = mode === "password" ? "" : label;
  entryText.maxLength = {password: 128, name: 64, address: 160}[mode];
  entryText.value = "";
  entryAction = action;
  entryInput = onInput;
  entry.showModal();
  reveal(entry, 0, 0, 0.72);
  if (!keyboard) {
    const Keyboard = window.SimpleKeyboard.default;
    keyboard = new Keyboard({
      layout: {
        default: ["1 2 3 4 5 6 7 8 9 0 {bksp}", "q w e r t y u i o p", "a s d f g h j k l",
                  "{shift} z x c v b n m {symbols}", "á é í ó ú ã õ ç , . {space}"],
        shift: ["! @ # $ % ^ & * ( ) {bksp}", "Q W E R T Y U I O P", "A S D F G H J K L",
                "{shift} Z X C V B N M {symbols}", "Á É Í Ó Ú Ã Õ Ç , . {space}"],
        symbols: ["! @ # $ % ^ & * ( ) {bksp}", "- _ + = [ ] { } < >", "? : ; ' \" / \\ | ` ~",
                  "{shift} ç â ê ô ü . , {symbols}", "{space}"]
      },
      display: {"{shift}": "Shift", "{bksp}": "⌫", "{symbols}": "123 / #", "{space}": "Space"},
      preventMouseDownDefault: true,
      preventMouseUpDefault: true,
      onKeyPress: key => {
        if (key === "{shift}" || key === "{symbols}") {
          const target = key === "{shift}" ? "shift" : "symbols";
          keyboard.setOptions({layoutName: keyboard.options.layoutName === target ? "default" : target});
        }
      },
      onChange: value => {
        entryText.value = value.slice(0, entryText.maxLength);
        entryInput?.(entryText.value);
      }
    });
    entryText.addEventListener("input", () => {
      keyboard.setInput(entryText.value);
      entryInput?.(entryText.value);
    });
    entryText.addEventListener("selectionchange", () =>
      keyboard.setCaretPosition(entryText.selectionStart, entryText.selectionEnd));
  }
  keyboard.setOptions({layoutName: "default", maxLength: entryText.maxLength});
  keyboard.clearInput();
  entryText.focus();
}

bind("entry-close", () => entry.close());
entry.addEventListener("close", () => {
  if (entry.open) return;
  entryInput = undefined;
  entryText.value = "";
  keyboard?.clearInput();
});
byId("entry-form").addEventListener("submit", async event => {
  event.preventDefault();
  if (byId("entry-submit").disabled) return;
  byId("entry-submit").disabled = true;
  try {
    await entryAction(entryText.value);
  } catch (error) {
    text("entry-status", error.message);
  } finally {
    byId("entry-submit").disabled = false;
  }
});

let refreshingNetwork = false;

async function refreshNetwork() {
  if (refreshingNetwork) return;
  refreshingNetwork = true;
  try {
    const data = await api("/network");
    text("network-status", data.status);
    const active = data.wifi.filter(link => link.connected || link.connecting);
    text("wifi-connected", active.map(link => link.ssid || link.interface).join(" · ") || "No Wi-Fi connected");
    const addresses = data.ipv4.map(record => {
      const row = document.createElement("li");
      const address = document.createElement("code");
      const interfaceName = document.createElement("span");
      address.textContent = record.address;
      interfaceName.textContent = record.interface;
      row.append(address, interfaceName);
      return row;
    });
    if (!addresses.length) {
      const empty = document.createElement("li");
      empty.textContent = "No IPv4 address assigned";
      addresses.push(empty);
    }
    byId("local-ip").replaceChildren(...addresses);
  } catch (error) {
    text("network-status", error.message);
  } finally {
    refreshingNetwork = false;
  }
}

async function scanWifi() {
  text("wifi-status", "Scanning…");
  byId("scan").disabled = true;
  try {
    const found = await api("/wifi/scan", {});
    byId("networks").replaceChildren(...found.map(network => {
      const connect = async password => {
        text("entry-status", "Joining network…");
        const result = await api("/wifi/join", {id: network.id, password});
        if (entry.open) entry.close();
        text("wifi-status", result.status);
        refreshNetwork();
      };
      const description = network.active ? "Connected" : network.mode === "unsupported" ? "Unsupported security" :
        network.mode === "open" ? "Open" : "Password";
      return item(`${network.ssid} · ${network.strength}% · ${description}`, () => {
        if (network.mode === "open") connect("").catch(error => text("wifi-status", error.message));
        else showKeyboard(`Join ${network.ssid}`, "password", connect);
      }, network.active || network.mode === "unsupported");
    }));
    if (screen === "wifi") revealRows("networks");
    text("wifi-status", found.length ? "Select a network" : "No networks found");
  } catch (error) { text("wifi-status", error.message); }
  finally { byId("scan").disabled = false; }
}
bind("scan", scanWifi);

let timeline = null;
const record = document.querySelector("#music .record");
let musicMotion = [];

function syncMusicMotion() {
  const playing = screen === "music" && !document.hidden && Boolean(timeline?.playing);
  record.dataset.playing = String(playing);
  if (!playing || kiosk || reducedMotion.matches) {
    for (const animation of musicMotion) animation.pause();
    return;
  }
  if (!musicMotion.length) {
    musicMotion = [
      animate(record.querySelector(".record-orbit"), {
        rotate: [0, 360], duration: 6200, ease: "linear", loop: true
      }),
      animate(record.querySelectorAll(".playback-bars i"), {
        scaleY: [0.26, 1], duration: (_, i) => 390 + (i % 3) * 115,
        delay: stagger(80, {from: "center"}), ease: "inOutSine", loop: true, alternate: true
      })
    ];
  } else {
    for (const animation of musicMotion) animation.resume();
  }
}

reducedMotion.addEventListener("change", () => {
  syncMusicMotion();
  if (kiosk || reducedMotion.matches) {
    for (const {meter, fraction} of instruments) meter.scaleX(fraction, 0);
  }
});

function songTime(milliseconds) {
  if (!Number.isFinite(milliseconds)) return "—:—";
  const seconds = Math.floor(milliseconds / 1000);
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

function paintTimeline() {
  let elapsed = timeline?.position;
  const duration = timeline?.duration;
  if (Number.isFinite(elapsed) && timeline.playing)
    elapsed += performance.now() - timeline.received;
  if (Number.isFinite(elapsed) && duration > 0) elapsed = Math.min(elapsed, duration);

  text("track-elapsed", songTime(elapsed));
  text("track-duration", songTime(duration));
  const bar = byId("track-progress");
  const hasTiming = duration > 0 && Number.isFinite(elapsed);
  bar.hidden = !hasTiming;
  if (hasTiming) {
    bar.max = duration;
    if (Math.abs(bar.value - elapsed) >= 50) bar.value = elapsed;
  }
}

function updateTimeline(connection) {
  if (!connection) {
    timeline = null;
  } else {
    const position = connection.positionMs;
    const duration = connection.durationMs > 0 ? connection.durationMs : null;
    const playing = connection.playback === "playing" || (!connection.playback && connection.streaming);
    const track = JSON.stringify([connection.name, connection.title, connection.artist, duration]);
    if (timeline?.track !== track || timeline?.position !== position || timeline?.playing !== playing)
      timeline = {track, position, duration, playing, received: performance.now()};
  }
  const labels = {playing: "Playing", paused: "Paused", stopped: "Stopped",
                  "forward-seek": "Seeking", "reverse-seek": "Seeking", error: "Playback unavailable"};
  text("playback-state", !connection ? "No audio source"
    : labels[connection.playback] ?? (connection.streaming ? "Audio active" : "Waiting for playback"));
  paintTimeline();
  syncMusicMotion();
}

let musicTrack;
function showConnection(state) {
  const connection = state.connection;
  const label = !state.powered ? "Bluetooth off"
    : !connection ? "No phone connected"
    : !connection.audioConnected ? `${connection.name} · Bluetooth link only`
    : `${connection.name} · Audio connected`;
  text("phone-connection", label);
  text("music-connection", connection?.streaming ? `${connection.name} · Audio active` : label);
  text("track-title", connection?.title || "Spotify");
  let detail = "Connect your phone for audio and playback controls.";
  if (!state.audioSink && state.powered) detail = "The Pi is not advertising Bluetooth audio.";
  else if (connection && !connection.audioConnected)
    detail = "In Phone, tap your paired device to connect music audio.";
  else if (connection?.artist) detail = connection.artist;
  else if (connection && !connection.mediaControls)
    detail = "Open Spotify on your phone and select the Pi as its audio output.";
  else if (connection) detail = connection.streaming ? "Playing through Telinha" : "Ready for phone playback";
  text("track-detail", detail);
  const track = connection ? JSON.stringify([connection.title, connection.artist]) : null;
  if (track && track !== musicTrack && screen === "music") {
    reveal(byId("track-title"), 9);
    reveal(record, 0, 0, 0.58);
  }
  musicTrack = track;
  updateTimeline(connection);
  document.querySelectorAll("[data-media]").forEach(button => { button.disabled = !connection; });
}

let pairing = false;
let phoneStatusOverride = null;
async function phoneState() {
  try {
    const state = await api("/bluetooth");
    showConnection(state);
    if (!phoneStatusOverride) text("phone-status", state.status);
    const confirmation = byId("pair-confirm");
    const showConfirmation = Boolean(state.confirmation) && confirmation.hidden;
    confirmation.hidden = !state.confirmation;
    if (showConfirmation && screen === "phone") reveal(confirmation, 5);
    text("accept", state.confirmation && state.confirmation !== "pairing" ? `Confirm ${state.confirmation}` : "Confirm");
    text("pair", state.visible ? "Stop pairing" : "Pair phone");
    byId("pair").disabled = state.busy && !state.visible;
    if (pairing && !state.busy) refreshDevices();
    pairing = state.busy;
  } catch (error) {
    text("phone-status", error.message);
    if (screen === "music") {
      text("music-connection", error.message);
      updateTimeline(null);
    }
  }
}
async function refreshDevices() {
  try {
    const devices = await api("/bluetooth/devices");
    byId("devices").replaceChildren(...devices.map(device => item(
      (device.name || device.address) + (device.audioConnected ? " · Audio connected"
        : device.connected ? " · Bluetooth link" : ""), async () => {
      phoneStatusOverride = "Connecting…";
      text("phone-status", phoneStatusOverride);
      try {
        phoneStatusOverride = (await api("/bluetooth/connect", {address: device.address})).status;
      } catch (error) { phoneStatusOverride = error.message; }
      text("phone-status", phoneStatusOverride);
      phoneState();
      if (screen === "phone") refreshDevices();
    })));
    if (screen === "phone") revealRows("devices");
  } catch (error) { text("phone-status", error.message); }
}
bind("paired", () => { phoneStatusOverride = null; refreshDevices(); });
bind("pair", async () => {
  phoneStatusOverride = null;
  try {
    const response = pairing ? await api("/bluetooth/answer", {answer: "cancel"}) : await api("/bluetooth/pair", {});
    if (response.busy === undefined) phoneStatusOverride = response.status;
    text("phone-status", response.status);
    if (response.busy !== undefined) phoneState();
  } catch (error) { text("phone-status", error.message); }
});
for (const [id, answer] of [["accept", "yes"], ["reject", "no"]]) {
  bind(id, () => api("/bluetooth/answer", {answer}).catch(error => text("phone-status", error.message)));
}
bind("music-phone", () => document.querySelector('[data-screen="phone"]').click());
const speakerLevel = byId("speaker-level");
const speakerMute = byId("speaker-mute");
let speakerState, speakerRevision = 0, speakerSaving = false;
let pendingSpeakerLevel, speakerTimer;

function showSpeakerVolume(state) {
  speakerState = state;
  speakerLevel.value = state.level;
  text("speaker-percent", `${state.level}%`);
  text("speaker-mute", state.muted ? "Unmute" : "Mute");
  text("speaker-status", "");
  speakerLevel.disabled = speakerMute.disabled = false;
}

async function refreshSpeakerVolume() {
  if (speakerSaving || pendingSpeakerLevel !== undefined) return;
  // Each read starts a systemd volume helper. Writes still update immediately.
  if (kiosk && performance.now() < nextVolumeRead) return;
  nextVolumeRead = performance.now() + 5000;
  const revision = speakerRevision;
  try {
    const state = await api("/speaker-volume");
    if (revision === speakerRevision) showSpeakerVolume(state);
  } catch (error) {
    if (revision !== speakerRevision) return;
    speakerLevel.disabled = speakerMute.disabled = true;
    text("speaker-status", error.message);
  }
}

async function saveSpeakerVolume(path, data) {
  ++speakerRevision;
  speakerSaving = true;
  speakerMute.disabled = true;
  try {
    speakerState = await api(path, data);
    if (pendingSpeakerLevel === undefined) showSpeakerVolume(speakerState);
  } catch (error) {
    if (pendingSpeakerLevel === undefined) {
      if (speakerState) showSpeakerVolume(speakerState);
      text("speaker-status", error.message);
    }
  } finally {
    speakerSaving = false;
    if (speakerTimer === undefined) sendSpeakerLevel();
  }
}

function sendSpeakerLevel() {
  speakerTimer = undefined;
  if (speakerSaving || pendingSpeakerLevel === undefined) return;
  const level = pendingSpeakerLevel;
  pendingSpeakerLevel = undefined;
  saveSpeakerVolume("/speaker-volume", {level});
}

speakerLevel.addEventListener("input", () => {
  ++speakerRevision;
  pendingSpeakerLevel = speakerLevel.valueAsNumber;
  text("speaker-percent", `${pendingSpeakerLevel}%`);
  clearTimeout(speakerTimer);
  speakerTimer = setTimeout(sendSpeakerLevel, 150);
});
speakerLevel.addEventListener("change", () => {
  clearTimeout(speakerTimer);
  sendSpeakerLevel();
});
bind("speaker-mute", () => {
  if (!speakerSaving) saveSpeakerVolume("/speaker-volume/mute", {muted: !speakerState.muted});
});
document.querySelectorAll("[data-media]").forEach(button => button.addEventListener("click", async () => {
  try {
    text("media-status", (await api("/bluetooth/media", {action: button.dataset.media})).status);
    phoneState();
  } catch (error) { text("media-status", error.message); }
}));

let map, positionMarker, routeLine, route, gps = null;
let hereTraffic = false, trafficEnabled = false, trafficLayer, trafficRefresh = 0;
let picking = null, locatePending = false, step = 0, progress = 0;
let navigation = null;
let destinationLabel = "";
const stops = {start: null, end: null};
const pins = {start: null, end: null};
let routeRevision = 0;

api("/health").then(data => {
  mapStart = data.mapStart;
  hereTraffic = data.hereTraffic;
  updateTraffic();
}).catch(() => {});

function showMap() {
  if (!map) {
    const [lat, lon, zoom] = mapStart;
    map = L.map("basemap", {fadeAnimation: !kiosk, zoomAnimation: !kiosk, zoomControl: false, attributionControl: false}).setView([lat, lon], zoom);
    L.tileLayer("/tiles/{z}/{x}/{y}.png", {
      maxZoom: 19, keepBuffer: kiosk ? 1 : 3, updateWhenIdle: true, updateWhenZooming: false
    }).addTo(map);
    map.on("zoomend", updateTraffic);
    map.on("click", event => {
      const point = [event.latlng.lat, event.latlng.lng];
      if (picking) select(picking, point);
      else if (!navigation) {
        const choose = item("Set destination here", () => {
          map.closePopup();
          openRoute(true);
          select("end", point);
          map.panInside(point, {padding: [36, 36]});
        });
        L.popup().setLatLng(event.latlng).setContent(choose).openOn(map);
      }
    });
    refreshPlaces().catch(error => text("places-status", error.message));
  }
  updateTraffic();
  requestAnimationFrame(() => map.invalidateSize());
}

function updateTraffic() {
  byId("traffic-toggle").hidden = !hereTraffic;
  byId("traffic-toggle").setAttribute("aria-pressed", String(trafficEnabled));
  const show = trafficEnabled && map;
  byId("traffic-status").hidden = !show;
  byId("traffic-credit").hidden = !show;
  if (!show) {
    if (trafficLayer) map.removeLayer(trafficLayer);
    return;
  }
  if (map.getZoom() < 8) text("traffic-status", "Zoom in for traffic");
  if (!trafficLayer) {
    const traffic = L.tileLayer("/traffic/{z}/{x}/{y}.png", {
      minZoom: 8, maxZoom: 19, zIndex: 2, keepBuffer: 1, updateWhenIdle: true,
      updateWhenZooming: false
    });
    let loaded = false;
    traffic.on("loading", () => {
      loaded = false;
      text("traffic-status", "Loading HERE traffic…");
    });
    traffic.on("tileload", () => { loaded = true; });
    traffic.on("load", () => {
      if (map.getZoom() >= 8) text("traffic-status", loaded ? "HERE traffic" : "HERE traffic unavailable");
    });
    trafficLayer = traffic;
  }
  if (!map.hasLayer(trafficLayer)) {
    trafficLayer.addTo(map);
    trafficRefresh = performance.now() + 120000;
  }
}

bind("traffic-toggle", () => {
  trafficEnabled = !trafficEnabled;
  updateTraffic();
});

function openRoute(open) {
  const panel = byId("route-panel");
  const opening = open && panel.hidden;
  panel.hidden = !open;
  if (opening) reveal(panel, 6);
  picking = null;
}
const mapMenu = byId("map-menu");
mapMenu.addEventListener("toggle", () => {
  if (mapMenu.open) reveal(mapMenu.querySelector(".map-menu-panel"), -6);
});
mapMenu.addEventListener("click", event => {
  if (event.target.closest("button")) mapMenu.open = false;
});
bind("open-route", () => addressKeyboard());
bind("route-details", () => openRoute(byId("route-panel").hidden));
bind("route-close", () => openRoute(false));
bind("locate", () => {
  locatePending = true;
  if (gps) positionMap(gps);
});
for (const [id, endpoint] of [["pick-start", "start"], ["pick-end", "end"]]) {
  bind(id, () => {
    picking = endpoint;
    text("route-status", `Tap the map to set the ${endpoint === "start" ? "start" : "destination"}.`);
  });
}
const homeKey = "telinha.home";
let home, placeRevision = 0;

function updateHome() {
  text("home-destination", home ? "Home" : "Set Home");
  byId("change-home").hidden = !home;
}
updateHome();

async function storePlace(name, label, point) {
  const place = await api("/map/places", {name, label, point});
  if (place.name === "Home") {
    home = place;
    ++placeRevision;
    updateHome();
  }
  return place;
}

async function refreshPlaces() {
  const revision = placeRevision;
  const places = await api("/map/places");
  if (revision !== placeRevision) return places;
  home = places.find(place => place.name === "Home");
  updateHome();
  let previousHome;
  try { previousHome = JSON.parse(localStorage.getItem(homeKey)); } catch {}
  if (!home && typeof previousHome?.label === "string" && Array.isArray(previousHome.point)) {
    places.unshift(await storePlace("Home", previousHome.label, previousHome.point));
  }
  if (home) {
    try { localStorage.removeItem(homeKey); } catch {}
  }
  return places;
}

function usePlace(place) {
  openRoute(true);
  select("end", place.point, place.label);
  map.setView(place.point, 15, {animate: false});
  text("route-status", `${place.name} · ${place.label}`);
}

const placesDialog = byId("saved-places");
bind("places-close", () => placesDialog.close());
bind("open-places", async () => {
  placesDialog.showModal();
  reveal(placesDialog, 6);
  const list = byId("places-list");
  list.replaceChildren();
  text("places-status", "Loading…");
  try {
    const places = await refreshPlaces();
    text("places-status", places.length ? "" : "Choose a destination on the map, then tap Save destination.");
    list.replaceChildren(...places.map(place => item(`${place.name} · ${place.label}`, () => {
      placesDialog.close();
      usePlace(place);
    })));
  } catch (error) { text("places-status", error.message); }
});

let lastAddressRequest = -Infinity;
function addressKeyboard(saveHome = false) {
  const results = byId("results");
  let timer, revision = 0;
  const suggest = (value, delay = 350) => {
    clearTimeout(timer);
    const current = ++revision;
    const query = value.trim();
    results.replaceChildren();
    if (query.length < 3) {
      text("entry-status", "Type at least 3 characters.");
      return;
    }
    text("entry-status", "Finding addresses…");
    timer = setTimeout(async () => {
      const active = () => entry.open && entryInput === suggest && revision === current;
      if (!active()) return;
      lastAddressRequest = performance.now();
      try {
        const matches = await api("/map/search", {query});
        if (!active()) return;
        text("entry-status", matches.length ? (saveHome ? "Select an address to save as Home." : "")
          : "No matching addresses.");
        results.replaceChildren(...matches.map(match => item(match.label, async () => {
          if (saveHome) {
            results.querySelectorAll("button").forEach(button => { button.disabled = true; });
            try {
              await storePlace("Home", match.label, match.point);
            } catch (error) {
              if (active()) {
                text("entry-status", error.message);
                results.querySelectorAll("button").forEach(button => { button.disabled = false; });
              }
              return;
            }
          }
          if (!active()) return;
          openRoute(true);
          select(saveHome ? "end" : byId("address-kind").value, match.point, match.label);
          entry.close();
          map.setView(match.point, 15, {animate: false});
          if (saveHome) text("route-status", `Home saved · ${match.label}`);
        })));
        if (matches.length) reveal(results);
      } catch (error) {
        if (!active()) return;
        if (error.status === 429) suggest(query, 1100);
        else text("entry-status", error.message);
      }
    }, Math.max(delay, lastAddressRequest + 1050 - performance.now()));
  };
  showKeyboard(saveHome ? "Set Home" : "Search address", "address", query => suggest(query, 0), suggest);
  byId("address-kind").hidden = saveHome;
  suggest("");
}

bind("change-home", () => {
  placesDialog.close();
  addressKeyboard(true);
});
bind("home-destination", () => {
  if (!home) {
    addressKeyboard(true);
    return;
  }
  usePlace(home);
});
bind("save-destination", () => {
  const point = stops.end;
  const label = destinationLabel;
  showKeyboard("Save destination", "name", async input => {
    const name = input.trim();
    if (!name) throw new Error("Enter a place name.");
    const place = await storePlace(name, label, point);
    entry.close();
    text("route-status", `${place.name} saved`);
  });
});
bind("from-gps", () => {
  if (gps) select("start", gps);
  else text("route-status", "Waiting for a GPS fix.");
});

function select(endpoint, point, label = point.map(value => value.toFixed(5)).join(", ")) {
  stops[endpoint] = point;
  if (endpoint === "end") {
    destinationLabel = label;
    byId("save-destination").hidden = false;
    byId("route-details").hidden = false;
  }
  picking = null;
  routeRevision++;
  byId("calculate").disabled = false;
  if (routeLine) map.removeLayer(routeLine);
  routeLine = undefined;
  route = undefined;
  byId("guidance").hidden = true;
  stopNavigation();
  byId("navigate").hidden = !stops.end;
  if (pins[endpoint]) map.removeLayer(pins[endpoint]);
  pins[endpoint] = L.marker(point, {icon: L.divIcon({
    className: endpoint === "start" ? "map-pin" : "map-pin end",
    html: endpoint === "start" ? "A" : "B", iconSize: [24, 24]
  })}).addTo(map);
  text("route-status", stops.end ? destinationLabel : "Choose a destination.");
}

async function calculate(origin = stops.start || gps, session = null) {
  if (!origin || !stops.end) {
    text("route-status", "Set a starting point or use GPS, then choose a destination.");
    return;
  }
  const revision = ++routeRevision;
  byId("calculate").disabled = true;
  if (session) session.routing = true;
  else text("route-status", "Calculating…");
  try {
    const next = await api("/map/route", {origin, destination: stops.end});
    if (revision !== routeRevision) return;
    route = next;
    route.projected = route.points.map(point => L.CRS.EPSG3857.project(L.latLng(point)));
    let meters = 0;
    route.distances = route.points.map((point, index) => {
      if (index > 0) meters += L.latLng(point).distanceTo(route.points[index - 1]);
      return meters;
    });
    if (routeLine) map.removeLayer(routeLine);
    routeLine = L.featureGroup([
      L.polyline(route.points, {color: "#fff", weight: 10, interactive: false}),
      L.polyline(route.points, {color: "#1565dc", weight: 6, interactive: false})
    ]).addTo(map);
    positionMarker?.bringToFront();
    step = 0;
    progress = 0;
    byId("guidance").hidden = false;
    text("route-status", `${route.kilometers.toFixed(1)} km · ${route.minutes} min`);
    showStep();
    if (session) {
      session.routing = false;
      if (gps) {
        positionMap(gps);
        updateStep(gps);
      } else {
        navigationMessage("Waiting for a GPS fix.");
      }
    } else if (route.points.length > 1) {
      map.fitBounds(routeLine.getBounds(), {
        animate: false,
        paddingTopLeft: [35, 35],
        paddingBottomRight: [35 + byId("route-panel").offsetWidth, 35]
      });
    }
  } catch (error) {
    if (revision !== routeRevision) return;
    if (session) {
      session.routing = false;
      session.retryAt = performance.now() + (error.status === 429 ? 1000 : 15000);
      navigationMessage(`Route unavailable. Retrying shortly. ${error.message}`);
    } else {
      text("route-status", error.message);
    }
  } finally {
    if (revision === routeRevision) byId("calculate").disabled = Boolean(navigation);
  }
}
bind("calculate", () => calculate());
bind("demo-route", () => {
  select("start", [-23.5614, -46.6559]);
  select("end", [-23.5504, -46.6351]);
  calculate();
});

function showStep() {
  if (route) text("instruction", route.steps[step]?.text || "");
}

function navigationMessage(instruction, distance = "") {
  text("navigation-distance", distance);
  text("navigation-instruction", instruction);
}

function stopNavigation() {
  byId("navigation-banner").hidden = true;
  byId("end-navigation").hidden = true;
  if (navigation) {
    ++routeRevision;
    navigation = null;
    byId("map").classList.remove("is-navigating");
    map.keyboard.enable();
    map.invalidateSize({pan: false});
    if (gps) map.panTo(gps, {animate: false});
    requestAnimationFrame(() => map.invalidateSize());
    byId("calculate").disabled = false;
  }
}

function navigateStep(delta) {
  if (!route || navigation) return;
  step = Math.min(route.steps.length - 1, Math.max(0, step + delta));
  showStep();
  const point = route.points[route.steps[step]?.start];
  if (point) map.panTo(point);
}
bind("prev-step", () => navigateStep(-1));
bind("next-step", () => navigateStep(1));
bind("end-navigation", stopNavigation);
bind("navigate", () => {
  if (navigation || !stops.end) return;
  byId("navigation-banner").hidden = false;
  byId("end-navigation").hidden = false;
  mapMenu.open = false;
  map.closePopup();
  openRoute(false);
  ++routeRevision;
  if (routeLine) map.removeLayer(routeLine);
  routeLine = undefined;
  route = undefined;
  byId("guidance").hidden = true;
  navigation = {offRouteFixes: 0, retryAt: 0, routing: false};
  byId("map").classList.add("is-navigating");
  map.keyboard.disable();
  map.invalidateSize({pan: false});
  byId("calculate").disabled = true;
  if (gps) {
    positionMap(gps);
    updateStep(gps);
  } else {
    navigationMessage("Waiting for a GPS fix.");
  }
});

function positionMap(point) {
  if (locatePending || navigation) {
    const zoom = navigation ? 17 : Math.max(16, map.getZoom());
    map.setView(point, zoom, {animate: false});
    locatePending = false;
  }
}
function updateStep(point) {
  const session = navigation;
  if (!session || session.routing || performance.now() < session.retryAt) return;
  if (!route) {
    navigationMessage("Calculating route…");
    calculate(point, session);
    return;
  }
  if (L.latLng(point).distanceTo(stops.end) <= 30) {
    stopNavigation();
    byId("navigation-banner").hidden = false;
    navigationMessage("You’ve arrived.");
    return;
  }
  let nearest = progress, distance = Infinity;
  const current = L.CRS.EPSG3857.project(L.latLng(point));
  const groundScale = Math.cos(point[0] * Math.PI / 180);
  for (let i = Math.max(0, Math.floor(progress) - 3); i + 1 < route.projected.length; i++) {
    const start = route.projected[i];
    const end = route.projected[i + 1];
    const dx = end.x - start.x, dy = end.y - start.y;
    const squared = dx * dx + dy * dy;
    const t = squared ? Math.max(0, Math.min(1,
      ((current.x - start.x) * dx + (current.y - start.y) * dy) / squared)) : 0;
    const meters = Math.hypot(start.x + t * dx - current.x,
                              start.y + t * dy - current.y) * groundScale;
    if (meters < distance) { nearest = i + t; distance = meters; }
  }
  if (distance > 90) {
    session.offRouteFixes++;
    if (session.offRouteFixes >= 3) {
      session.offRouteFixes = 0;
      navigationMessage("Off route · recalculating…");
      calculate(point, session);
    }
    return;
  }
  session.offRouteFixes = 0;
  progress = Math.max(progress, nearest);
  const next = route.steps.findIndex(maneuver => maneuver.start >= progress);
  step = next < 0 ? route.steps.length - 1 : next;
  showStep();
  const segment = Math.floor(progress);
  const startDistance = route.distances[segment];
  const segmentLength = (route.distances[segment + 1] ?? startDistance) - startDistance;
  const remaining = route.distances[route.steps[step]?.start] - startDistance - segmentLength * (progress - segment);
  const label = remaining >= 1000 ? `${(remaining / 1000).toFixed(1)} km`
    : remaining >= 10 ? `${Math.round(remaining / 10) * 10} m` : "";
  navigationMessage(route.steps[step]?.text || "Continue along the route.", label);
}

async function gpsState() {
  try {
    const response = await api("/gps");
    gps = response.position;
    text("gps-status", response.status);
    if (!gps) {
      if (positionMarker) { map.removeLayer(positionMarker); positionMarker = null; }
      if (navigation) {
        navigation.offRouteFixes = 0;
        navigationMessage("Waiting for a GPS fix.");
      }
      return;
    }
    if (!positionMarker) positionMarker = L.circleMarker(gps, {
      radius: 9, color: "#fff", weight: 3, fillColor: "#168786", fillOpacity: 1,
      className: "gps-position", interactive: false
    }).addTo(map);
    else if (!positionMarker.getLatLng().equals(gps)) positionMarker.setLatLng(gps);
    positionMap(gps);
    updateStep(gps);
  } catch (error) {
    gps = null;
    if (navigation) {
      navigation.offRouteFixes = 0;
      navigationMessage("GPS unavailable.");
    }
    text("gps-status", error.message);
  }
}

async function poll() {
  if (polling || document.hidden || screen === "home") return;
  polling = true;
  try {
    if (screen === "map") {
      if (trafficEnabled && map.getZoom() >= 8 && performance.now() >= trafficRefresh) {
        trafficRefresh = performance.now() + 120000;
        trafficLayer.redraw();
      }
      await gpsState();
    }
    if (screen === "phone") await phoneState();
    if (screen === "music") await Promise.all([phoneState(), refreshSpeakerVolume()]);
  } finally { polling = false; }
}
setInterval(poll, 1200);
setInterval(() => { if (screen === "music" && timeline?.playing) paintTimeline(); }, 250);
setInterval(() => { if (screen === "wifi") refreshNetwork(); }, 4000);
connectDash();
if (screen === "map") showMap();
