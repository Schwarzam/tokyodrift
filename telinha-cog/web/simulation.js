for (const screen of document.querySelectorAll("iframe")) {
  new ResizeObserver(([entry]) => {
    screen.style.transform = "scale(" + entry.contentRect.width / Number(screen.width) + ")";
  }).observe(screen.parentElement);
}
