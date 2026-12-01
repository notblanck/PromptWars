"use strict";

const element = (id) => document.getElementById(id);
const format = new Intl.NumberFormat(undefined, {maximumFractionDigits: 1});
const layers = [
  ["zone", "Priority zones", "#ac76dd"],
  ["affected", "Affected area", "#2295d4"],
  ["period", "Water extent", "#3ac7e6"],
  ["road", "Road status", "#4baa91"],
  ["route", "Proposed routes", "#f6c050"],
  ["detection", "Detected objects", "#5cc1fa"],
  ["damage", "Building indicators", "#e8738e"],
  ["facility", "Facilities", "#eeebfb"],
];
const classColors = {person: "#fff184", vehicle: "#54c7f9", building: "#edb9ff"};
const damageColors = {none: "#87e7ba", minor: "#f5c759", major: "#ff9299", destroyed: "#f06382"};
const roadColors = {open: "#6bdbb2", degraded: "#ffbf72", blocked: "#ff7b94"};
let leafletMap;
let mission;
let background;
let selectedPeriod = "after";
let displayed = {};
let shownLayers = {};
let boundsByZone = {};
let loadVersion = 0;
const offlinePayload = element("local-mission");
const hostedDemo = offlinePayload?.dataset.hosted === "true";

function create(tag, text, className) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
}

function status(message, error = false) {
  const region = element("status");
  region.textContent = message;
  region.classList.toggle("error", error);
}

function resourceText(resources) {
  const singular = {teams: "team", boats: "boat", ambulances: "ambulance", supplies: "supply unit"};
  return Object.entries(resources).filter(([, count]) => count).map(([name, count]) => {
    const unit = singular[name] || name;
    return `${format.format(count)} ${unit}${count === 1 ? "" : "s"}`;
  }).join(", ");
}

function title(props) {
  const words = {
    zone: () => `Priority ${props.rank} · ${props.name} (${props.score}/100)`,
    road: () => `${props.id} · ${props.status} · ${format.format(props.length_m)} m`,
    route: () => `${props.facility} to ${props.zone} · ${format.format(props.distance_m)} m`,
    damage: () => `Building #${props.track_id} · ${props.damage} indicator`,
    detection: () => `${props.object_class} track #${props.track_id}`,
    facility: () => `${props.name} · ${props.facility_type}`,
    affected: () => `Affected area · ${format.format(props.area_m2)} m²`,
    water_before: () => `Before-event water · ${format.format(props.area_m2)} m²`,
    water_after: () => `After-event water · ${format.format(props.area_m2)} m²`,
  };
  return words[props.kind]?.() || "Mission feature";
}

function mapColor(props) {
  return {
    zone: "#d9b5f9", road: roadColors[props.status], route: "#fff187",
    detection: classColors[props.object_class], damage: damageColors[props.damage],
    facility: "#e9efff", affected: "#51c6ff", water_before: "#6298d2", water_after: "#51b7e4",
  }[props.kind] || "#ffffff";
}

function mapLayer(features) {
  return L.geoJSON(features, {
    pointToLayer: (record, coordinates) => L.circleMarker(coordinates, {
      radius: record.properties.kind === "facility" ? 7 : 5, color: "#142238", weight: 2,
      fillColor: mapColor(record.properties), fillOpacity: 1,
    }),
    style: (record) => {
      const kind = record.properties.kind;
      return {color: mapColor(record.properties), fillOpacity: kind === "zone" ? .08 : .29,
        weight: kind === "route" ? 4 : 2, dashArray: record.properties.status === "blocked" ? "5 5" : undefined};
    },
    onEachFeature: (record, layer) => {
      layer.bindPopup(create("p", title(record.properties)));
      if (record.properties.kind === "zone") boundsByZone[record.properties.id] = layer.getBounds();
    },
  });
}

function drawLayers(fit = false) {
  Object.values(displayed).forEach((group) => leafletMap.removeLayer(group));
  displayed = {};
  boundsByZone = Object.create(null);
  const features = mission.map.features;
  const fitted = new L.LatLngBounds();
  if (background) {
    leafletMap.removeLayer(background);
    background = null;
  }
  const preview = mission.map.imagery_previews?.[selectedPeriod];
  if (preview?.image?.startsWith("data:image/png;base64,")) {
    background = L.imageOverlay(preview.image, preview.bounds, {opacity: .5, alt: ""}).addTo(leafletMap);
    fitted.extend(background.getBounds());
  }
  const renderOrder = ["zone", "period", "affected", "road", "damage", "route", "detection", "facility"];
  for (const name of renderOrder) {
    const kind = name === "period" ? `water_${selectedPeriod}` : name;
    const active = shownLayers[name] && !(name === "affected" && selectedPeriod === "before");
    const group = mapLayer(features.filter((record) => record.properties.kind === kind));
    if (group.getBounds().isValid()) fitted.extend(group.getBounds());
    if (active) group.addTo(leafletMap);
    displayed[name] = group;
  }
  if (fit) {
    if (fitted.isValid()) leafletMap.fitBounds(fitted, {padding: [24, 24], maxZoom: 20});
    else leafletMap.setView([0, 0], 2);
  }
}

function renderLegend() {
  const container = element("layer-controls");
  container.querySelectorAll("label").forEach((label) => label.remove());
  for (const [key, label, color] of layers) {
    const setting = create("label");
    const input = create("input");
    input.type = "checkbox";
    input.checked = shownLayers[key] = true;
    input.addEventListener("change", () => {
      shownLayers[key] = input.checked;
      drawLayers();
    });
    const swatch = create("i");
    swatch.setAttribute("aria-hidden", "true");
    swatch.style.setProperty("--legend", color);
    setting.append(input, swatch, create("span", label));
    container.append(setting);
  }
}

function showRankedZones(plan) {
  const pane = element("priorities");
  pane.replaceChildren();
  element("plan-summary").textContent = plan.summary;
  for (const row of plan.zones) {
    const card = create("article", undefined, "zone-card");
    const header = create("h3");
    const button = create("button", undefined, "zone-button");
    button.type = "button";
    button.setAttribute("aria-label", `Zoom to priority ${row.rank}: ${row.name}`);
    button.append(create("span", `#${row.rank}`, "rank"), create("span", row.name, "zone-name"),
      create("span", `${row.score}/100`, "score"));
    button.addEventListener("click", () => {
      const bounds = boundsByZone[row.zone_id];
      if (bounds) leafletMap.fitBounds(bounds, {padding: [20, 20], maxZoom: 20});
    });
    header.append(button);
    card.append(header, create("p", row.explanation));
    if (row.assignments.length) {
      const list = create("ul", undefined, "assignment");
      for (const item of row.assignments) {
        const resources = resourceText(item.resources);
        list.append(create("li", `${item.facility_name} · ${format.format(item.distance_m)} m · ${resources}`));
      }
      card.append(list);
    }
    const unmet = resourceText(row.unmet);
    if (unmet) card.append(create("p", `Unassigned: ${unmet}`, "unmet"));
    pane.append(card);
  }
}

function showAccuracy(summary) {
  const container = element("accuracy");
  const accuracy = summary.accuracy;
  if (!accuracy) {
    container.replaceChildren(create("p", "Accuracy metric unavailable. Supply surveyed control points."));
    return;
  }
  const complete = accuracy.count === summary.expected_controls;
  let result = "Incomplete control coverage";
  if (complete) result = accuracy.passed ? "Pass" : "Fail";
  const origin = summary.synthetic ? "synthetic controls" : "surveyed controls";
  container.replaceChildren(
    create("p", `${result} · Mean ${format.format(accuracy.mean_m)} m against a 10 m target`),
    create("p", `${accuracy.count}/${summary.expected_controls} ${origin} · RMSE ${format.format(accuracy.rmse_m)} m · P90 ${format.format(accuracy.p90_m)} m`),
  );
}

function render(data) {
  mission = data;
  const {summary, plan} = data;
  status("");
  element("results").hidden = false;
  element("mission-label").textContent = summary.synthetic ? "Synthetic mission" : "User-supplied mission";
  const metrics = Object.entries({
    "Person tracks": summary.objects.person,
    "Vehicle tracks": summary.objects.vehicle,
    "Building tracks": summary.objects.building,
    "Affected area": `${format.format(summary.affected_m2)} m²`,
  }).map(([label, value]) => {
    const card = create("div", undefined, "metric");
    card.append(create("p", label, "metric-label"), create("strong", value));
    return card;
  });
  element("metrics").replaceChildren(...metrics);
  const roadText = `Roads: ${summary.roads.open} open · ${summary.roads.degraded} degraded · ${summary.roads.blocked} blocked. ${plan.routing_note}`;
  element("road-summary").textContent = data.map.context_attribution
    ? `${roadText} ${data.map.context_attribution}.` : roadText;
  element("imagery-toggle").hidden = !summary.imagery.includes("before");
  selectPeriod("after", false);
  showRankedZones(plan);
  showAccuracy(summary);
  if (!leafletMap) {
    leafletMap = L.map("map", {maxZoom: 22, zoomAnimation: false, zoomSnap: .25});
    L.control.scale({imperial: false}).addTo(leafletMap);
  }
  renderLegend();
  leafletMap.invalidateSize();
  drawLayers(true);

  const showDownloads = !offlinePayload || hostedDemo;
  element("downloads-panel").hidden = !showDownloads;
  element("video-panel").hidden = !showDownloads;
  if (showDownloads) {
    const base = `/api/missions/${encodeURIComponent(summary.id)}/downloads`;
    const artifactUrl = (key) => hostedDemo
      ? `./demo/${summary.files[key].split("/").map(encodeURIComponent).join("/")}`
      : `${base}/${key}`;
    const downloads = {geojson: "Detection GeoJSON", csv: "Detection CSV", map: "Map layers",
      video: "Annotated video", plan: "Response plan", trace: "Agent trace",
      accuracy: "Control accuracy JSON", accuracy_plot: "Pose noise plot", report: "Offline HTML report"};
    element("downloads").replaceChildren(...Object.entries(downloads).map(([key, label]) => {
      const row = create("li");
      const link = create("a", label);
      link.href = artifactUrl(key);
      if (hostedDemo) link.download = "";
      row.append(link);
      return row;
    }));
    element("mission-video").src = hostedDemo ? artifactUrl("video") : `${base}/video?inline=true`;
  }
}

function selectPeriod(period, redraw = true) {
  selectedPeriod = period;
  document.querySelectorAll("[data-period]").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.period === period));
  });
  if (redraw && leafletMap) drawLayers();
}

async function request(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const failure = await response.json().catch(() => ({}));
    throw new Error(typeof failure.detail === "string" ? failure.detail : "Mission request failed.");
  }
  return response.json();
}

async function loadMission(id) {
  const version = ++loadVersion;
  status("Loading mission…");
  const data = await request(`/api/missions/${encodeURIComponent(id)}`);
  if (version === loadVersion) render(data);
}

async function loadList(selectedId) {
  const {missions} = await request("/api/missions");
  const select = element("mission-select");
  select.replaceChildren(...missions.map((summary) => {
    const option = create("option", summary.id);
    option.value = summary.id;
    return option;
  }));
  if (!missions.length) {
    select.append(create("option", "No missions yet"));
    select.disabled = true;
    status("Run a synthetic mission to generate the dashboard and downloads.");
    return;
  }
  select.disabled = false;
  select.value = selectedId || missions[0].id;
  await loadMission(select.value);
}

document.querySelectorAll("[data-period]").forEach((button) => {
  button.addEventListener("click", () => selectPeriod(button.dataset.period));
});

if (offlinePayload) {
  element("mission-controls").hidden = true;
  try { render(JSON.parse(offlinePayload.textContent)); }
  catch { status("The embedded mission results could not be read.", true); }
} else {
  element("mission-select").addEventListener("change", (event) => {
    loadMission(event.target.value).catch((failure) => status(failure.message, true));
  });
  element("run-demo").addEventListener("click", async () => {
    const button = element("run-demo");
    button.disabled = true;
    status("Processing the sample video and preparing the response plan…");
    try {
      const result = await request("/api/missions", {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({mode: "synthetic"}),
      });
      await loadList(result.id);
    } catch (failure) {
      status(failure.message, true);
    } finally {
      button.disabled = false;
    }
  });
  loadList().catch((failure) => status(failure.message, true));
}
