// Copy this file and its matching JSON to create an independent driver display.
import { canvas, indicators, label, status } from "./drawing.js";

export function mount(root, {accent}) {
  const ctx = canvas(root);
  const white = "#f2f6fa", muted = "#a5b1b9";
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let animation, rpm = 0, frame;

  function dial(x, value, max, caption, display, color) {
    const fraction = Math.max(0, Math.min(1, (value || 0)/max));
    const angle = f => Math.PI * (.75 + f * 1.5);
    ctx.save();
    ctx.translate(x, 204);
    ctx.lineCap = "round";
    for (const [end, ink] of [[1, "#27333e"], [fraction, color]]) {
      ctx.beginPath();
      ctx.arc(0, 0, 159, angle(0), angle(end));
      ctx.strokeStyle = ink;
      ctx.lineWidth = 12;
      ctx.stroke();
    }
    for (let i = 0; i <= 40; i++) {
      ctx.save();
      ctx.rotate(angle(i / 40));
      ctx.fillStyle = i % 5 ? "#67727c" : white;
      ctx.fillRect(130, -1, i % 5 ? 6 : 14, 2);
      ctx.restore();
    }
    label(ctx, display ?? "—", 0, 24, 76, white);
    label(ctx, caption, 0, 65, 21, color);
    label(ctx, "0", -95, 139, 16, muted);
    label(ctx, max, 95, 139, 16, muted);
    ctx.restore();
  }

  function draw() {
    const r = frame.reading || {};
    ctx.fillStyle = "#090f16";
    ctx.fillRect(0, 0, 1280, 400);
    dial(225, r.speed, 240, "km/h", r.speed, accent);
    dial(1055, rpm, 8000, "RPM", r.rpm, rpm >= 7000 ? "#ff5147" : "#72cafe");
    label(ctx, status(frame), 640, 49, 17, accent);
    indicators(ctx, r, 466, 78, 62);
    const rows = [["analog_temp", "ANALOG", "°C"], ["digital_temp", "DIGITAL", "°C"],
                  ["throttle", "THROTTLE", "%"], ["fuel", "FUEL", "%"]];
    rows.forEach(([key, title, unit], i) => {
      const y = 171 + i*57;
      ctx.fillStyle = "#22303c";
      ctx.fillRect(461, y+15, 358, 1);
      label(ctx, title, 463, y, 18, muted, "left");
      label(ctx, (r[key] ?? "—") + " " + unit, 817, y, 31, white, "right");
    });
  }

  return {
    update(next) {
      frame = next;
      cancelAnimationFrame(animation);
      const from = rpm, to = next.reading?.rpm ?? 0;
      const start = performance.now();
      function tick(now) {
        const t = Math.min(1, Math.max(0, (now-start)/110));
        rpm = from + (to-from) * (1-(1-t)**3);
        draw();
        if (t < 1) animation = requestAnimationFrame(tick);
      }
      if (reduced.matches || !next.reading || from === to) {
        rpm = to;
        draw();
      } else tick(start);
    },
    destroy() { cancelAnimationFrame(animation); }
  };
}
