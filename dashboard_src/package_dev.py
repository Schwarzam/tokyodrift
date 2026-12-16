"""Build a portable source ZIP using only app source and selected web dependencies."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
VENDOR = {
    "animejs": ["LICENSE.md", "dist/bundles/anime.esm.min.js"],
    "htm": ["LICENSE", "dist/htm.module.js"],
    "preact": ["LICENSE", "dist/preact.module.js"],
    "leaflet": ["LICENSE", "dist/leaflet.js", "dist/leaflet.css", "dist/images/*.png"],
    "simple-keyboard": ["LICENSE", "build/index.js", "build/css/index.css"],
}


def package():
    archive = ROOT / "telinha-dev.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as output:
        for pattern in ("README.md", "run.py", "requirements.txt", "package*.json", "package_dev.py",
                        "backend/*.py", "tests/*.py", "web/*.js", "web/*.json", "web/*.css", "web/*.html",
                        "deploy/*.py", "deploy/*.sh", "deploy/*.service", "deploy/*.conf", "deploy/*.socket"):
            for path in sorted(ROOT.glob(pattern)):
                output.write(path, "telinha-cog/" + path.relative_to(ROOT).as_posix())
        for name, patterns in VENDOR.items():
            for pattern in patterns:
                subdir = pattern.split("/", 1)[-1] if "/" in pattern else pattern
                if name == "animejs":
                    subdir = Path(pattern).name
                vendor = ROOT / "vendor" / name
                source = vendor if vendor.exists() else ROOT / "node_modules" / name
                files = list(source.glob(subdir if source == vendor else pattern))
                if not files:
                    raise FileNotFoundError(f"Missing {name}/{pattern}. Run npm ci --ignore-scripts.")
                for path in files:
                    target = Path("telinha-cog/vendor") / name / Path(subdir).parent / path.name
                    output.write(path, target.as_posix())
    print(archive)


if __name__ == "__main__":
    package()
