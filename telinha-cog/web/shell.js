import { ClusterControls } from "./cluster.js";
import { Component, render } from "/vendor/preact/preact.module.js";
import { html, DashPage, MapsPage, MusicPage, PhonePage, WifiPage, EntryDialog } from "./pages.js";

const pages = [
  {id: "dash", label: "Dash", icon: "◴", Page: DashPage},
  {id: "map", label: "Maps", icon: "⌖", Page: MapsPage},
  {id: "music", label: "Music", icon: "♪", Page: MusicPage},
  {id: "phone", label: "Phone", icon: "◈", Page: PhonePage},
  {id: "wifi", label: "Wi-Fi", icon: "◌", Page: WifiPage}
];

class DashboardShell extends Component {
  state = { screen: this.props.initialScreen };

  navigate(next) {
    if (next !== this.state.screen)
      this.setState({screen: next}, () => this.props.onNavigate(next));
  }

  toggleTheme() {
    const root = document.documentElement;
    root.dataset.theme = root.dataset.theme === "light" ? "dark" : "light";
    localStorage.setItem("telinha.theme", root.dataset.theme);
  }

  render(_props, { screen }) {
    return html`
      <aside class="rail">
        ${this.props.initialScreen === "home"
          ? html`<button class="mark" aria-label="Home" onClick=${() => this.navigate("home")}></button>`
          : html`<div class="mark" aria-label="Telinha"></div>`}
        <nav aria-label="Screens">
          ${pages.map(({id, label, icon}) => html`
            <button key=${id} data-screen=${id} class=${screen === id ? "active" : ""}
                    aria-current=${screen === id ? "page" : undefined} onClick=${() => this.navigate(id)}>
              <span aria-hidden="true">${icon}</span>${label}
            </button>`)}
        </nav>
        <button id="theme" class="theme" aria-label="Switch appearance" onClick=${() => this.toggleTheme()}>◐</button>
      </aside>
      <main>
        ${screen === "home" && html`
          <section id="home" class="screen">
            <div class="spread">
              <h1>Telinha</h1>
              <button class="primary" id="dash-controls" onClick=${() => this.navigate("dash")}>Dash & runs</button>
            </div>
            <div class="shortcuts">
              ${pages.slice(1).map(({id, label, icon}) => html`
                <button key=${id} onClick=${() => this.navigate(id)}>
                  <span aria-hidden="true">${icon}</span>${label}
                </button>`)}
            </div>
          </section>`}
        ${pages.map(({id, Page}) => id === "dash" && this.props.initialScreen === "home"
          ? screen === "dash" && html`<${ClusterControls} key="controls" />`
          : html`<${Page} key=${id} hidden=${screen !== id} />`)}</main>
      <${EntryDialog} />
    `;
  }
}

export function mountDashboard(onNavigate, initialScreen) {
  document.documentElement.dataset.theme = localStorage.getItem("telinha.theme") === "light" ? "light" : "dark";
  render(html`<${DashboardShell} initialScreen=${initialScreen} onNavigate=${onNavigate} />`, document.getElementById("app"));
}
