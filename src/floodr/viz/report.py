"""Produce one portable HTML file with inlined maps and mission data."""

import json
from pathlib import Path
from typing import Any

STATIC = Path(__file__).with_name("static")


def write_html_report(
    output: Path, summary: dict[str, Any], map_data: dict[str, Any], plan: dict[str, Any],
    *, hosted: bool = False,
) -> None:
    """Embed local Leaflet, dashboard assets and inert escaped JSON."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    policy = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
              "img-src data:; base-uri 'none'; form-action 'none'")
    if hosted:
        policy += "; media-src 'self'"
        html = html.replace("Local workspace", "Hosted demo", 1)
        html = html.replace(
            "Review flood extent, observed objects and proposed resource assignments.",
            "Explore a precomputed synthetic flood mission and download its results.", 1,
        )
    html = html.replace("<head>", f'<head>\n  <meta http-equiv="Content-Security-Policy" content="{policy}">', 1)
    payload = json.dumps({"summary": summary, "map": map_data, "plan": plan},
                         ensure_ascii=True, allow_nan=False)
    payload = payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    replacements = {
        '<link rel="stylesheet" href="/assets/vendor/leaflet.css">':
            ("vendor/leaflet.css", "<style>{}</style>"),
        '<link rel="stylesheet" href="/assets/dashboard.css">':
            ("dashboard.css", "<style>{}</style>"),
        '<script src="/assets/vendor/leaflet.js"></script>':
            ("vendor/leaflet.js", "<script>{}</script>"),
        '<script src="/assets/dashboard.js"></script>':
            ("dashboard.js", "<script>{}</script>"),
    }
    for placeholder, (asset, wrapper) in replacements.items():
        content = (STATIC / asset).read_text(encoding="utf-8")
        html = html.replace(placeholder, wrapper.format(content))
    mode = ' data-hosted="true"' if hosted else ""
    html = html.replace("<!-- MISSION_PAYLOAD -->",
                        f'<script type="application/json" id="local-mission"{mode}>' + payload + "</script>")
    # Preserve Leaflet's redistribution notice in the standalone report.
    license_text = (STATIC / "vendor/leaflet-LICENSE.txt").read_text(encoding="utf-8")
    html = html.replace("</head>", "<!--\n" + license_text + "\n-->\n</head>", 1)
    output.write_text(html, encoding="utf-8")
