import { Component } from "/vendor/preact/preact.module.js";
import { html } from "./pages.js";
import { api } from "./api.js";

const channels = {
  speed: "Speed · km/h", rpm: "Engine · RPM", analog_temp: "Analog · °C",
  digital_temp: "Digital · °C", throttle: "Throttle · %", fuel: "Fuel · %"
};

function Plot({data, field}) {
  const col = data.fields.indexOf(field) + 1;
  let low = Infinity, high = -Infinity;
  for (const row of data.rows) {
    if (!Number.isFinite(row[col])) continue;
    low = Math.min(low, row[col]);
    high = Math.max(high, row[col]);
  }
  if (!Number.isFinite(low)) return html`<p>No samples for this channel.</p>`;
  const duration = data.rows[data.rows.length - 1][0];
  let path = "", move = true;
  for (const row of data.rows) {
    if (!Number.isFinite(row[col])) { move = true; continue; }
    const x = 68 + 752 * row[0] / (duration || 1);
    const y = high === low ? 90 : 162 - 144 * (row[col] - low) / (high - low);
    path += (move ? "M" : "L") + x.toFixed(1) + " " + y.toFixed(1) + (move ? "h0.1" : "");
    move = false;
  }
  return html`<svg class="run-plot" viewBox="0 0 840 205" role="img"
      aria-label=${channels[field] + ", min " + low + ", max " + high}>
    <path d="M68 18H820 M68 90H820 M68 162H820" stroke="currentColor" opacity=".2" />
    <path d=${path} fill="none" stroke="var(--accent)" stroke-width="3" stroke-linecap="round" />
    <text x="58" y=${low === high ? 96 : 24} text-anchor="end">${high}</text>
    ${low !== high && html`<text x="58" y="168" text-anchor="end">${low}</text>`}
    <text x="68" y="195">0 s</text>
    <text x="820" y="195" text-anchor="end">${duration.toFixed(1)} s</text>
  </svg>`;
}

export class ClusterControls extends Component {
  state = {field: "speed", busy: false};

  componentDidMount() {
    this.refresh();
    this.timer = setInterval(() => {
      if (this.state.info?.recording && !this.pending) this.refresh();
    }, 3000);
  }

  componentWillUnmount() { clearInterval(this.timer); }

  async refresh(action = "") {
    if (this.pending && !action) return;
    const version = this.version = (this.version || 0) + 1;
    this.pending = true;
    this.setState({busy: !!action, error: ""});
    try {
      const info = await api("/cluster" + action, action ? {} : undefined);
      if (version !== this.version) return;
      this.setState({info});
      const latest = info.runs[0]?.id;
      if (latest && (!this.state.run || action === "/record/stop")) this.load(latest);
    } catch (error) {
      if (version === this.version) this.setState({error: error.message});
    } finally {
      if (version === this.version) {
        this.pending = false;
        this.setState({busy: false});
      }
    }
  }

  async load(run) {
    this.requested = run;
    this.setState({run, data: null, error: ""});
    try {
      const data = await api("/cluster/runs/" + run);
      if (this.requested === run) this.setState({data});
    } catch (error) {
      if (this.requested === run) this.setState({error: error.message, run: null});
    }
  }

  render(_, {info, busy, run, data, field, error}) {
    const recording = info?.recording;
    return html`<section class="screen cluster-controls" id="cluster-controls">
      <header>
        <h1>Dash & runs</h1>
        ${info && html`<div class="row">
          <strong>${info.simulation ? "Simulation" : "Live feed"}</strong>
          <button id="record-run" class="primary" disabled=${busy}
            onClick=${() => this.refresh(recording ? "/record/stop" : "/record/start")}>
            ${recording ? "■ Stop & save" : "● Record run"}
          </button>
        </div>`}
      </header>
      ${!info && !error && html`<p>Loading dashboards…</p>`}
      ${(error || info?.error) && html`<p role="alert">${error || info.error}
        <button onClick=${() => this.refresh()}>Retry</button></p>`}
      ${info && html`<div class="layout-options">
        ${Object.entries(info.layouts).map(([key, layout]) => html`
          <button key=${key} data-layout=${key} aria-pressed=${info.current === key} disabled=${busy}
            style=${{"--dial": layout.accent}} onClick=${() => this.refresh("/layout/" + key)}>
            ${layout.name} ${info.current === key ? "✓" : ""}
          </button>`)}
      </div>
      <div class="run-history panel">
        <div class="spread">
          <h2>Saved runs</h2>
          ${info.runs.length > 0 && html`<div class="row">
            <select aria-label="Run" value=${run} onChange=${e => this.load(Number(e.target.value))}>
              ${info.runs.map(r => html`<option key=${r.id} value=${r.id}>
                ${new Date(r.id).toLocaleString()} · ${r.simulation ? "Sim" : "Live"}
              </option>`)}
            </select>
            <select aria-label="Plot channel" value=${field} onChange=${e => this.setState({field: e.target.value})}>
              ${Object.entries(channels).map(([id, name]) => html`<option value=${id}>${name}</option>`)}
            </select>
          </div>`}
        </div>
        ${!info.runs.length && html`<p>${recording ? "Recording… Stop to view the plot." : "Record a run to plot your telemetry over time."}</p>`}
        ${data && html`<${Plot} data=${data} field=${field} />`}
      </div>`}
    </section>`;
  }
}
