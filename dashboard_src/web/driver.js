// One dashboard owns the entire driver display. The host owns transport and switching.
const host = document.querySelector("main");
const error = document.querySelector("#error");
let instance, current;

async function render(frame) {
  const layout = frame.layout;
  if (!layout) throw new Error("No dashboard selected");
  const key = JSON.stringify(layout);
  if (current !== key) {
    const module = await import(layout.module);
    const panel = document.createElement("div");
    panel.style.cssText = "width:100%;height:100%";
    const next = module.mount(panel.attachShadow({mode: "open"}), layout);
    if (typeof next?.update !== "function") throw new Error("Dashboard must return update(frame)");
    instance?.destroy?.();
    host.replaceChildren(panel);
    instance = next;
    current = key;
  }
  instance.update(frame);
}

async function poll() {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 1500);
  try {
    const response = await fetch("/api/telemetry", {signal: controller.signal});
    if (!response.ok) throw new Error("Telemetry unavailable");
    await render(await response.json());
    error.hidden = true;
    host.hidden = false;
  } catch (reason) {
    host.hidden = true;
    error.textContent = "Dashboard unavailable · " + reason.message;
    error.hidden = false;
  } finally {
    clearTimeout(timeout);
    setTimeout(poll, error.hidden ? 125 : 1000);
  }
}
poll();
