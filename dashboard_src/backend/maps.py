import json
import math
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

AGENT = "TelinhaCog/0.1 (personal Raspberry Pi car display)"
OSM = "https://tile.openstreetmap.org"
PHOTON = os.environ.get("TELINHA_SEARCH_URL", "https://photon.komoot.io/api/")
VALHALLA = os.environ.get("TELINHA_ROUTING_URL", "https://valhalla1.openstreetmap.de/route")
PACK = os.environ.get("TELINHA_MAP_PACK")
HERE_KEY = os.environ.get("TELINHA_HERE_API_KEY", "").strip()


def start_position():
    configured = os.environ.get("TELINHA_MAP_START")
    if not configured and PACK:
        try:
            with closing(sqlite3.connect(Path(PACK).resolve().as_uri() + "?mode=ro", uri=True)) as db:
                row = db.execute("SELECT value FROM metadata WHERE name = 'center'").fetchone()
                configured = row[0] if row else None
        except (OSError, sqlite3.Error):
            pass
    if configured:
        try:
            lon, lat, zoom = map(float, configured.split(","))
            if -85 <= lat <= 85 and -180 <= lon <= 180 and math.isfinite(zoom):
                return [lat, lon, max(1, min(19, round(zoom)))]
        except ValueError:
            pass
    return [20, 0, 2]


def request(url, headers=None):
    return urlopen(Request(url, headers={"User-Agent": AGENT, **(headers or {})}), timeout=10)


def search(text):
    with request(PHOTON + "?" + urlencode({"q": text, "limit": 5})) as response:
        data = json.load(response)
    results = []
    for feature in data.get("features", [])[:5]:
        lon, lat = feature["geometry"]["coordinates"]
        props = feature["properties"]
        street = " ".join(filter(None, (props.get("street"), props.get("housenumber"))))
        label = ", ".join(dict.fromkeys(filter(None, (
            props.get("name"), street, props.get("district"), props.get("city"), props.get("state"),
            props.get("country")))))
        if label:
            results.append({"label": label, "point": [lat, lon]})
    return results


def decode_shape(encoded):
    index = lat = lon = 0
    points = []
    while index < len(encoded):
        deltas = []
        for _ in range(2):
            value = shift = 0
            while index < len(encoded) and shift < 35:
                byte = ord(encoded[index]) - 63
                index += 1
                if not 0 <= byte <= 63:
                    raise ValueError("Invalid route shape")
                value |= (byte & 31) << shift
                if byte < 32:
                    deltas.append(~(value >> 1) if value & 1 else value >> 1)
                    break
                shift += 5
            else:
                raise ValueError("Incomplete route shape")
        lat += deltas[0]
        lon += deltas[1]
        points.append([lat / 1e6, lon / 1e6])
    return points


def route(origin, destination):
    locations = [{"lat": lat, "lon": lon} for lat, lon in (origin, destination)]
    params = {"locations": locations, "costing": "auto", "language": "pt-BR", "units": "kilometers"}
    query = urlencode({"json": json.dumps(params, separators=(",", ":"))})
    with request(VALHALLA + "?" + query, {"X-Client-Id": "telinha-cog"}) as response:
        trip = json.load(response)["trip"]
    leg, = trip["legs"]
    points = decode_shape(leg["shape"])
    return {"points": points, "kilometers": trip["summary"]["length"],
            "minutes": round(trip["summary"]["time"] / 60),
            "steps": [{"text": step["instruction"], "start": step["begin_shape_index"]}
                      for step in leg["maneuvers"]]}


def traffic_tile(z, x, y):
    query = urlencode({"apiKey": HERE_KEY})
    with request(f"https://traffic.maps.hereapi.com/v3/flow/mc/{z}/{x}/{y}/png?{query}") as response:
        image = response.read(1024 * 1024 + 1)
        if not image.startswith(b"\x89PNG\r\n\x1a\n") or len(image) > 1024 * 1024:
            raise ValueError("Invalid traffic tile")
        return image


def tile(z, x, y, conditional_headers):
    if PACK:
        uri = Path(PACK).resolve().as_uri() + "?mode=ro"
        try:
            with closing(sqlite3.connect(uri, uri=True)) as db:
                data = db.execute("SELECT tile_data FROM tiles WHERE zoom_level=? AND tile_column=? AND tile_row=?",
                                  (z, x, (1 << z) - 1 - y)).fetchone()
        except sqlite3.Error:
            return 503, b"", {}
        if not data:
            return 404, b"", {}
        image = data[0]
        kind = "image/png" if image.startswith(b"\x89PNG") else "image/jpeg" if image.startswith(b"\xff\xd8") else "image/webp"
        return 200, image, {"Content-Type": kind, "Cache-Control": "public, max-age=3600"}
    try:
        with request(f"{OSM}/{z}/{x}/{y}.png", conditional_headers) as response:
            headers = {name: response.headers[name] for name in (
                "Cache-Control", "Expires", "ETag", "Last-Modified") if name in response.headers}
            headers.setdefault("Content-Type", "image/png")
            return 200, response.read(1024 * 1024), headers
    except HTTPError as error:
        with error:
            if error.code == 304:
                return 304, b"", {name: error.headers[name] for name in (
                    "Cache-Control", "Expires", "ETag", "Last-Modified") if name in error.headers}
            raise
