import { mountDashboard } from "./shell.js";

const byId = id => document.getElementById(id);
const text = (id, value) => {
  const element = byId(id);
  const next = String(value ?? "");
  if (element.textContent !== next) element.textContent = next;
};
const bind = (id, action) => byId(id).addEventListener("click", action);

async function api(path, data) {
  const response = await fetch("/api" + path, data === undefined ? {} : {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Telinha-Request": "1"},
    body: JSON.stringify(data)
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const error = new Error(typeof body.detail === "string" ? body.detail : "Service unavailable.");
    error.status = response.status;
    throw error;
  }
  return response.json();
}

function item(label, action, disabled = false) {
  const button = document.createElement("button");
  button.textContent = label;
  button.disabled = disabled;
  button.addEventListener("click", action);
  return button;
}

let screen = "dash";
let polling = false;
let mapStart = [20, 0, 2];

mountDashboard(next => {
  screen = next;
  if (screen === "map") showMap();
  if (screen === "phone") refreshDevices();
  if (screen === "wifi") refreshNetwork();
  if (screen === "dash") connectDash();
  else stopDash();
  poll();
});

let dashSocket, retryDash, renderHandle, heartbeat, pendingFrame;

function renderDash(frame) {
  const reading = frame?.reading;
  for (const field of ["speed", "rpm", "coolant", "throttle", "fuel"])
    text(field, reading?.[field] ?? "—");
  text("dash-status", !frame ? "Connecting" : !reading ? "Dash data unavailable"
    : frame.simulation ? "Simulation" : "Live dash data");
}

function stopDash() {
  clearTimeout(retryDash);
  clearTimeout(heartbeat);
  cancelAnimationFrame(renderHandle);
  renderHandle = null;
  pendingFrame = null;
  const socket = dashSocket;
  dashSocket = null;
  if (socket) socket.close();
}

function connectDash() {
  if (dashSocket || screen !== "dash" || document.hidden) return;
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
      renderHandle = requestAnimationFrame(() => {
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
});

const entry = byId("entry");
const entryText = byId("entry-text");
let entryAction;
let keyboard;

function showKeyboard(title, mode, action) {
  text("entry-title", title);
  text("entry-submit", mode === "password" ? "Connect" : "Search");
  text("entry-status", "");
  byId("results").replaceChildren();
  byId("address-kind").hidden = mode === "password";
  entryText.type = mode === "password" ? "password" : "text";
  entryText.maxLength = mode === "password" ? 128 : 160;
  entryText.value = "";
  entryAction = action;
  entry.showModal();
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
      onChange: value => { entryText.value = value.slice(0, entryText.maxLength); }
    });
    entryText.addEventListener("input", () => keyboard.setInput(entryText.value));
    entryText.addEventListener("selectionchange", () =>
      keyboard.setCaretPosition(entryText.selectionStart, entryText.selectionEnd));
  }
  keyboard.setOptions({layoutName: "default", maxLength: entryText.maxLength});
  keyboard.clearInput();
  entryText.focus();
}

bind("entry-close", () => entry.close());
entry.addEventListener("close", () => {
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
    text("wifi-status", found.length ? "Select a network" : "No networks found");
  } catch (error) { text("wifi-status", error.message); }
  finally { byId("scan").disabled = false; }
}
bind("scan", scanWifi);

let timeline = null;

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
    const playing = connection.playback === "playing";
    const track = JSON.stringify([connection.name, connection.title, connection.artist, duration]);
    if (timeline?.track !== track || timeline?.position !== position || timeline?.playing !== playing)
      timeline = {track, position, duration, playing, received: performance.now()};
  }
  const labels = {playing: "Playing", paused: "Paused", stopped: "Stopped",
                  "forward-seek": "Seeking", "reverse-seek": "Seeking", error: "Playback unavailable"};
  text("playback-state", !connection ? "No audio source"
    : labels[connection.playback] ?? (connection.streaming ? "Audio active" : "Waiting for playback"));
  paintTimeline();
}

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
    byId("pair-confirm").hidden = !state.confirmation;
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

let googleMode = false;
let googleRequest = 0;

api("/health").then(data => {
  mapStart = data.mapStart;
  byId("map-provider").hidden = !data.googleEmbed;
}).catch(() => {});

async function googleMap(options) {
  const request = ++googleRequest;
  const response = await api("/map/google", options);
  if (!googleMode || request !== googleRequest) return;
  const frame = document.createElement("iframe");
  frame.title = "Google Maps";
  frame.setAttribute("sandbox", "allow-scripts allow-same-origin");
  frame.referrerPolicy = "strict-origin-when-cross-origin";
  frame.src = response.url;
  byId("google-layout").replaceChildren(frame);
}

function setMapProvider(google) {
  if (google) stopNavigation();
  googleMode = google;
  ++googleRequest;
  byId("street-map-layout").hidden = google;
  byId("google-layout").hidden = !google;
  byId("open-route").hidden = google;
  byId("locate").hidden = google;
  byId("google-search").hidden = !google;
  byId("google-route").hidden = !google || !stops.end || !(stops.start || gps);
  text("map-provider", google ? "Street map" : "Google Maps");
  if (google) {
    googleMap({mode: "view"}).catch(error => text("gps-status", error.message));
  } else {
    byId("google-layout").replaceChildren();
    showMap();
  }
}

bind("map-provider", () => setMapProvider(!googleMode));
bind("google-route", () => {
  googleMap({mode: "directions", origin: stops.start || gps, destination: stops.end})
    .catch(error => text("gps-status", error.message));
});
bind("google-search", () => {
  showKeyboard("Find a place on Google Maps", "address", async query => {
    await googleMap({mode: "place", query});
    entry.close();
  });
  byId("address-kind").hidden = true;
});

let map, positionMarker, routeLine, route, gps = null;
let picking = null, locatePending = false, step = 0, progress = 0;
let navigation = null;
const stops = {start: null, end: null};
const pins = {start: null, end: null};
let routeRevision = 0;

function showMap() {
  if (googleMode) return;
  if (!map) {
    const [lat, lon, zoom] = mapStart;
    map = L.map("basemap", {zoomControl: false, attributionControl: false}).setView([lat, lon], zoom);
    L.control.zoom({position: "topright"}).addTo(map);
    L.tileLayer("/tiles/{z}/{x}/{y}.png", {
      maxZoom: 19, keepBuffer: 3, updateWhenIdle: true, updateWhenZooming: false
    }).addTo(map);
    map.on("click", event => {
      if (picking) select(picking, [event.latlng.lat, event.latlng.lng]);
    });
  }
  requestAnimationFrame(() => map.invalidateSize());
}

function openRoute(open) {
  byId("route-panel").hidden = !open;
  picking = null;
  requestAnimationFrame(() => map.invalidateSize());
}
bind("open-route", () => openRoute(byId("route-panel").hidden));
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
bind("find-address", () => {
  showKeyboard("Search address", "address", async query => {
    const results = byId("results");
    text("entry-status", "Searching…");
    const matches = await api("/map/search", {query});
    text("entry-status", matches.length ? "Select a result" : "No addresses found");
    results.replaceChildren(...matches.map(match => item(match.label, () => {
      select(byId("address-kind").value, match.point);
      entry.close();
      map.setView(match.point, 15);
    })));
  });
});
bind("from-gps", () => {
  if (gps) select("start", gps);
  else text("route-status", "Waiting for a GPS fix.");
});

function select(endpoint, point) {
  stops[endpoint] = point;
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
  text("route-status", stops.end && (stops.start || gps) ? "Ready to calculate." : "Choose the other point.");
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
    routeLine = L.polyline(route.points, {color: "#177bc5", weight: 6, opacity: .9}).addTo(map);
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
      map.fitBounds(routeLine.getBounds(), {padding: [35, 35]});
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
  text("navigate", "Start navigation");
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
bind("navigate", () => {
  if (navigation) {
    stopNavigation();
    return;
  }
  if (googleMode) setMapProvider(false);
  byId("navigation-banner").hidden = false;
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
  text("navigate", "End navigation");
  if (gps) {
    positionMap(gps);
    updateStep(gps);
  } else {
    navigationMessage("Waiting for a GPS fix.");
  }
});

function positionMap(point) {
  if (locatePending || navigation) {
    const zoom = Math.max(16, map.getZoom());
    const center = navigation
      ? map.unproject(map.project(point, zoom).subtract([0, map.getSize().y * .14]), zoom)
      : point;
    map.setView(center, zoom, {animate: false});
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
    if (googleMode) {
      byId("google-route").hidden = !stops.end || !(stops.start || gps);
      return;
    }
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
      radius: 8, color: "#fff", weight: 2, fillColor: "#168786", fillOpacity: 1
    }).addTo(map);
    else positionMarker.setLatLng(gps);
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
  if (polling) return;
  polling = true;
  try {
    if (screen === "map") await gpsState();
    if (screen === "phone") await phoneState();
    if (screen === "music") await Promise.all([phoneState(), refreshSpeakerVolume()]);
  } finally { polling = false; }
}
setInterval(poll, 1200);
setInterval(() => { if (screen === "music" && timeline?.playing) paintTimeline(); }, 250);
setInterval(() => { if (screen === "wifi") refreshNetwork(); }, 4000);
connectDash();
