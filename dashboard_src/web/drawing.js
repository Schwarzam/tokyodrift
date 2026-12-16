import { lamps } from "./lamps.js";

export function canvas(root) {
  const el = document.createElement("canvas");
  el.width = 1280;
  el.height = 400;
  el.style.cssText = "display:block;width:100%;height:100%";
  root.append(el);
  return el.getContext("2d");
}

export function label(ctx, value, x, y, size, color, align = "center") {
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.font = "bold " + size + "px sans-serif";
  ctx.fillText(value, x, y);
}

export function status(frame) {
  return (frame.recording ? "REC · " : "") +
    (!frame.reading ? "DATA UNAVAILABLE" : frame.simulation ? "SIMULATION" : "LIVE");
}

const symbols = lamps.map(([name, color, path]) => [name, color, new Path2D(path)]);
export function indicators(ctx, reading, x, y, spacing = 48) {
  ctx.save();
  ctx.translate(x, y);
  ctx.lineWidth = 3;
  ctx.lineCap = ctx.lineJoin = "round";
  for (const [name, color, path] of symbols) {
    const turn = name.endsWith("_turn");
    ctx.globalAlpha = reading[name] && (!turn || reading.turn_lit !== false) ? 1 : .17;
    ctx.fillStyle = ctx.strokeStyle = color;
    if (turn) ctx.fill(path);
    ctx.stroke(path);
    ctx.translate(spacing, 0);
  }
  ctx.restore();
}
