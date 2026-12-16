import { lamps } from "./lamps.js";
import { h } from "/vendor/preact/preact.module.js";
import htm from "/vendor/htm/htm.module.js";

export const html = htm.bind(h);

const divisions = 80;
// A steep rise from idle that flattens across the top of the cluster.
function tachY(i) {
  return 76 + 184 * (1 - i / divisions) ** 4;
}

function Tachometer() {
  const ticks = Array.from({length: divisions + 1}, (_, i) => i);
  return html`<g class="tach">
    <defs>
      <clipPath id="tach-window">
        <rect id="rpm-fill" width="880" height="340" style="transform: scaleX(0)" />
      </clipPath>
      <g id="tach-bars">
        ${ticks.slice(0, -1).map(i => html`<path key=${i} class=${i >= 70 ? "hot" : ""}
          d=${`M${11*i + 1} ${tachY(i)} l9 ${tachY(i+1)-tachY(i)} v55 l-9 ${tachY(i)-tachY(i+1)} Z`} />`)}
      </g>
    </defs>
    <g transform="translate(60 0)">
      ${ticks.map(i => html`<g key=${i} transform=${`translate(${11*i} ${tachY(i)})`}
          class=${i >= 70 ? "hot" : ""}>
        <rect x="-1" y=${i % 5 ? -10 : -19} width=${i % 10 ? 2 : 4} height=${i % 5 ? 6 : 15} />
        ${i % 10 === 0 && html`<text y="-26" class="tach-number">${i/10}</text>`}
      </g>`)}
      <use href="#tach-bars" opacity=".17" />
      <g clip-path="url(#tach-window)"><use href="#tach-bars" /></g>
    </g>
    <text x="820" y="174" class="legend">×1000 RPM</text>
  </g>`;
}

function Lamps() {
  return html`<g stroke-width="3" stroke-linejoin="round" stroke-linecap="round">
    ${lamps.map(([name, color, path], i) => html`<path key=${name} data-lamp=${name}
      transform=${`translate(${315+i*66} 352)`} stroke=${color} fill=${name.endsWith("_turn") ? color : "none"}
      d=${path}><title>${name.replaceAll("_", " ")}</title></path>`)}
  </g>`;
}

function AuxiliaryGauge({field, label, unit, x}) {
  return html`<g transform=${`translate(${x} 436)`}>
    <text x="100" class="legend">${label}</text>
    <text x="100" y="46" class="aux-value"><tspan id=${field}>—</tspan> ${unit}</text>
    <rect y="62" width="200" height="13" opacity=".18" />
    <rect id=${field + "-fill"} y="62" width="200" height="13" style="transform: scaleX(0)" />
    ${Array.from({length: 19}, (_, i) => html`<rect key=${i} x=${10*(i+1)-1} y="61" width="3" height="15" fill="#090706" />`)}
  </g>`;
}

export function DashPage({ hidden }) {
  return html`<section id="dash" class="screen" aria-label="Dash" hidden=${hidden}>
    <svg viewBox="0 0 1000 540" width="100%" height="100%">
      <${Tachometer} />
      <g class="readouts">
        <text id="dash-status" x="62" y="49">Connecting</text>
        <text id="speed" x="490" y="316">—</text>
        <text x="701" y="313" class="legend">km/h</text>
        <text id="rpm" x="852" y="278">—</text>
        <text x="852" y="313" class="legend">RPM</text>
      </g>
      <path d="M60 397 H940 M279 415 V511 M499 415 V511 M719 415 V511" stroke="#61371e" stroke-width="2" />
      <${Lamps} />
      <g class="auxiliary">
        <${AuxiliaryGauge} field="analog_temp" label="Analog temp" unit="°C" x=${69} />
        <${AuxiliaryGauge} field="digital_temp" label="Digital temp" unit="°C" x=${289} />
        <${AuxiliaryGauge} field="throttle" label="Throttle" unit="%" x=${509} />
        <${AuxiliaryGauge} field="fuel" label="Fuel" unit="%" x=${729} />
      </g>
    </svg>
  </section>`;
}

export function MapsPage({ hidden }) {
  return html`<section id="map" class="screen map-screen" hidden=${hidden}>
      <div class="map-layout" id="street-map-layout">
        <div class="map-viewport">
          <div id="basemap" aria-label="Street map"></div>
          <div id="navigation-banner" class="panel" hidden>
            <div class="navigation-message" role="status">
              <span id="navigation-distance"></span>
              <span id="navigation-instruction"></span>
            </div>
            <button id="end-navigation" hidden>End</button>
          </div>
          <button id="open-route" class="map-action primary" aria-label="Search address" title="Search address"><span class="search-icon" aria-hidden="true"></span></button>
          <button id="locate" class="map-action" aria-label="Locate me" title="Locate me"><span class="locate-icon" aria-hidden="true"></span></button>
          <details id="map-menu">
            <summary class="map-action" aria-label="Map options" title="Map options">···</summary>
            <div class="panel map-menu-panel">
              <button id="home-destination">Set Home</button>
              <button id="open-places">Saved places</button>
              <button id="traffic-toggle" aria-pressed="false" hidden>Traffic</button>
              <button id="route-details" hidden>Route details</button>
              <p id="gps-status" class="status" role="status"></p>
            </div>
          </details>
          <div id="traffic-status" class="map-chip" role="status" hidden></div>
          <small class="map-credits">© OpenStreetMap contributors<span id="traffic-credit" hidden> · Traffic © HERE</span></small>
        <aside id="route-panel" class="panel" hidden>
          <div class="spread"><h2>Route</h2><button id="route-close" aria-label="Close route panel">×</button></div>
          <p id="route-status" role="status">Choose a destination.</p>
          <button id="navigate" class="primary" hidden>Start navigation</button>
          <button id="save-destination" hidden>Save destination</button>
          <details class="route-options">
            <summary>Route options</summary>
            <div class="row">
              <button id="pick-start">Pick start</button><button id="pick-end">Pick destination</button>
            </div>
            <div class="row">
              <button id="from-gps">Use GPS</button><button id="calculate">Preview route</button>
            </div>
            <div id="guidance" hidden>
              <p id="instruction" role="status"></p>
              <div class="row">
                <button id="prev-step" aria-label="Previous instruction">‹</button>
                <button id="next-step" aria-label="Next instruction">›</button>
              </div>
            </div>
            <button id="demo-route" class="subtle">Example route</button>
          </details>
        </aside>
        </div>
      </div>
      <dialog id="saved-places">
        <div class="spread"><h2>Saved places</h2><button id="places-close" aria-label="Close saved places">×</button></div>
        <p id="places-status" role="status"></p>
        <div id="places-list" class="device-list"></div>
        <button id="change-home" hidden>Change Home</button>
      </dialog>
  </section>`;
}

export function MusicPage({ hidden }) {
  return html`<section id="music" class="screen" hidden=${hidden}>
      <header><h1>Music</h1><p class="status" id="music-connection" role="status">Checking Bluetooth…</p></header>
      <div class="now-playing panel">
        <div class="record" aria-hidden="true">
          <span class="record-orbit"></span>
          <div class="playback-bars">${Array.from({length: 7}, (_, index) => html`<i key=${index}></i>`)}</div>
        </div>
        <div class="track">
          <p id="playback-state" class="playback-state" role="status">Checking audio…</p>
          <h2 id="track-title">Spotify</h2>
          <p id="track-detail">Connect your phone for audio and playback controls.</p>
        </div>
        <div class="timeline">
          <progress id="track-progress" aria-label="Song progress" max="1" value="0"></progress>
          <div class="spread track-times"><time id="track-elapsed">—:—</time><time id="track-duration">—:—</time></div>
        </div>
        <div class="transport" aria-label="Playback controls">
          <button data-media="Previous">Previous</button>
          <button data-media="Play" class="primary">Play</button>
          <button data-media="Pause">Pause</button>
          <button data-media="Next">Next</button>
        </div>
        <div class="speaker-volume">
          <label for="speaker-level">Volume</label>
          <input id="speaker-level" type="range" min="0" max="100" disabled />
          <output id="speaker-percent" for="speaker-level">—</output>
          <button id="speaker-mute" disabled>Mute</button>
          <p id="speaker-status" role="status"></p>
        </div>
      </div>
      <div class="spread music-footer">
        <p id="media-status" role="status"></p>
        <button id="music-phone" class="subtle">Phone settings</button>
      </div>
  </section>`;
}

export function PhonePage({ hidden }) {
  return html`<section id="phone" class="screen" hidden=${hidden}>
      <header><h1>Phone</h1><p class="status" id="phone-connection" role="status">Checking Bluetooth…</p></header>
      <div class="row controls"><button class="primary" id="pair">Pair phone</button><button id="paired">Refresh devices</button></div>
      <p id="phone-status" role="status"></p>
      <div class="row" id="pair-confirm" hidden><button id="accept">Confirm</button><button id="reject">Reject</button></div>
      <div id="devices" class="device-list"></div>
  </section>`;
}

export function WifiPage({ hidden }) {
  return html`<section id="wifi" class="screen" hidden=${hidden}>
      <header><h1>Wi-Fi</h1><p id="network-status" class="status" role="status">Checking connection…</p></header>
      <div class="network-overview">
        <article>
          <label>Current Wi-Fi</label>
          <p id="wifi-connected" class="network-value">Checking…</p>
        </article>
        <article>
          <label>Local IPv4 for SSH</label>
          <ul id="local-ip" class="ip-list"><li>Checking…</li></ul>
        </article>
      </div>
      <button class="primary" id="scan">Scan networks</button>
      <p id="wifi-status" role="status"></p>
      <div id="networks" class="device-list"></div>
  </section>`;
}

export function EntryDialog() {
  return html`<dialog id="entry">
    <div class="spread"><h2 id="entry-title">Search address</h2><button id="entry-close" aria-label="Close input">×</button></div>
    <form id="entry-form">
      <div class="row">
        <select id="address-kind" aria-label="Set route point"><option value="end">Destination</option><option value="start">Start</option></select>
        <input id="entry-text" aria-label="Address or password" autocomplete="off" autocapitalize="off" spellcheck="false" required />
        <button class="primary" id="entry-submit" type="submit">Search</button>
      </div>
    </form>
    <p id="entry-status" role="status"></p>
    <div id="results" class="device-list" aria-label="Address suggestions"></div>
    <div class="simple-keyboard" aria-label="Touch keyboard"></div>
  </dialog>`;
}
