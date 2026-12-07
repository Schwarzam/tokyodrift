import { h } from "/vendor/preact/preact.module.js";
import htm from "/vendor/htm/htm.module.js";

export const html = htm.bind(h);

export function DashPage({ hidden }) {
  return html`<section id="dash" class="screen" hidden=${hidden}>
      <header><h1>Dash</h1><p id="dash-status" class="status">Connecting</p></header>
      <div class="dials">
        <article class="lead"><label>Speed</label><strong id="speed">—</strong><small>km/h</small></article>
        <article class="lead"><label>Engine speed</label><strong id="rpm">—</strong><small>rpm</small></article>
      </div>
      <div class="secondary">
        <article><label>Coolant</label><div><strong id="coolant">—</strong> <small>°C</small></div></article>
        <article><label>Throttle</label><div><strong id="throttle">—</strong> <small>%</small></div></article>
        <article><label>Fuel</label><div><strong id="fuel">—</strong> <small>%</small></div></article>
      </div>
  </section>`;
}

export function MapsPage({ hidden }) {
  return html`<section id="map" class="screen map-screen" hidden=${hidden}>
      <div class="map-toolbar">
        <button id="open-route" class="primary">Plan route</button>
        <button id="locate">Locate me</button>
        <button id="map-provider" hidden>Google Maps</button>
        <button id="google-search" hidden>Find a place</button>
        <button id="google-route" hidden>Show route</button>
        <button id="navigate" class="primary" hidden>Start navigation</button>
        <p id="gps-status" class="status" role="status"></p>
      </div>
      <div id="navigation-banner" class="panel" role="status" hidden>
        <span id="navigation-distance"></span>
        <span id="navigation-instruction"></span>
      </div>
      <div class="map-layout" id="street-map-layout">
        <div class="map-viewport">
          <div id="basemap" aria-label="Street map"></div>
          <small class="map-credits">© OpenStreetMap contributors</small>
        </div>
        <aside id="route-panel" class="panel" hidden>
          <div class="spread"><h2>Route</h2><button id="route-close" aria-label="Close route panel">×</button></div>
          <div class="row">
            <button id="pick-start">Start</button><button id="pick-end">Destination</button>
          </div>
          <button id="find-address">Search address</button>
          <div class="row">
            <button id="from-gps">Use GPS</button><button id="calculate" class="primary">Calculate</button>
          </div>
          <p id="route-status" role="status">Choose a destination. Set a start to preview a different route.</p>
          <div id="guidance" hidden>
            <p id="instruction" role="status"></p>
            <div class="row">
              <button id="prev-step" aria-label="Previous instruction">‹</button>
              <button id="next-step" aria-label="Next instruction">›</button>
            </div>
          </div>
          <button id="demo-route" class="subtle">Example route</button>
        </aside>
      </div>
      <div id="google-layout" hidden></div>
  </section>`;
}

export function MusicPage({ hidden }) {
  return html`<section id="music" class="screen" hidden=${hidden}>
      <header><h1>Music</h1><p class="status" id="music-connection" role="status">Checking Bluetooth…</p></header>
      <div class="now-playing panel">
        <div class="record" aria-hidden="true"><span></span></div>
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
      <div class="simple-keyboard" aria-label="Touch keyboard"></div>
    </form>
    <p id="entry-status" role="status"></p>
    <div id="results" class="device-list"></div>
  </dialog>`;
}
