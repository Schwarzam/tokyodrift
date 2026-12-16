// Browser equivalent of the Pi's native S2000 and Track instruments.
import { canvas, indicators, label, status } from "./drawing.js";

export function mount(root, spec) {
  const ctx = canvas(root);
  const {accent, digits, tachRise, speedX, rpmX} = spec;
  return {
    update(frame) {
      const r = frame.reading || {};
      ctx.fillStyle = spec.background;
      ctx.fillRect(0, 0, 1280, 400);
      for (let i = 0; i <= 80; i++) {
        const x = 40 + i * 15, y = 58 + Math.round(tachRise * (1 - i / 80) ** 4);
        const ink = i >= 70 ? "#ff4935" : accent;
        const h = i % 5 ? 5 : 13;
        ctx.fillStyle = ink;
        ctx.fillRect(x, y-h-3, 2, h);
        if (!(i % 10)) label(ctx, i / 10, x, y-26, 32, ink);
        ctx.globalAlpha = r.rpm > i * 100 ? 1 : .2;
        if (i < 80) ctx.fillRect(x+1, y, 12, 44);
        ctx.globalAlpha = 1;
      }
      label(ctx, "×1000 RPM", 1120, 134, 19, accent);
      label(ctx, r.speed ?? "—", speedX+180, 253, 134, digits);
      label(ctx, "km/h", speedX+355, 247, 19, accent, "left");
      label(ctx, r.rpm ?? "—", rpmX+140, 214, 64, digits);
      label(ctx, "RPM", rpmX+140, 251, 20, digits);
      indicators(ctx, r, spec.lampsX+2, spec.lampsY+2);
      label(ctx, status(frame), tachRise ? 38 : 882, tachRise ? 34 : 256, 16, digits, "left");
      ctx.fillStyle = accent;
      ctx.fillRect(40, 281, 1200, 1);
      spec.gauges.forEach((key, i) => {
        const x = 190 + 300*i, temp = key.endsWith("_temp");
        const fraction = temp ? (r[key]-40)/95 : r[key]/100;
        label(ctx, key.replace("_", " ").toUpperCase(), x, 312, 19, accent);
        label(ctx, (r[key] ?? "—") + (temp ? " °C" : " %"), x, 361, 37, digits);
        ctx.fillStyle = accent;
        for (let j = 0; j < 18; j++) {
          ctx.globalAlpha = j < fraction*18 ? 1 : .2;
          ctx.fillRect(x-135+j*15, 376, 12, 12);
        }
        ctx.globalAlpha = 1;
      });
    }
  };
}
