import { AMENITIES, PriceModel } from "./model.js";
import { comparePhotos, loadEncoder } from "./search.js";

const $ = (id) => document.getElementById(id);
const json = async (file) => (await fetch(file)).json();
const euros = (n) => `${Math.round(n).toLocaleString("en-US")} €`;
const nice = (area) => area.replace(" (Bordeaux)", "").replaceAll(" - ", ", ");
const capital = (s) => s[0].toUpperCase() + s.slice(1);
const make = (tag, props = {}, ...children) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children);
  return e;
};
const svg = (tag, props) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(props)) e.setAttribute(k, v);
  return e;
};

const RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
const color = (share) => {
  const at = Math.min(Math.max(share, 0), 1) * (RAMP.length - 1);
  const i = Math.min(Math.floor(at), RAMP.length - 2);
  const [a, b] = [RAMP[i], RAMP[i + 1]].map((h) => [1, 3, 5].map((k) => parseInt(h.slice(k, k + 2), 16)));
  return `rgb(${a.map((v, k) => Math.round(v + (b[k] - v) * (at - i))).join(" ")})`;
};

const [file, info, map] = await Promise.all([json("data/price_model.json"), json("data/price_model_info.json"), json("data/areas.json")]);
const model = new PriceModel(file, info);
const form = $("home");
const home = { accommodates: 4, bedrooms: 2, beds: 2, bathrooms: 1 };

// form
const STEPS = [["accommodates", "Guests", 1, 16, 1], ["bedrooms", "Bedrooms", 0, 8, 1], ["beds", "Beds", 1, 16, 1], ["bathrooms", "Bathrooms", 0.5, 6, 0.5]];
for (const [key, label, min, max, step] of STEPS) {
  const value = make("output", { value: home[key] });
  const button = (sign, name) => make("button", {
    type: "button", textContent: sign < 0 ? "−" : "+", ariaLabel: `${name} ${label.toLowerCase()}`,
    onclick: () => {
      home[key] = Math.min(max, Math.max(min, home[key] + sign * step));
      update();
    },
  });
  const [less, more] = [button(-1, "Fewer"), button(1, "More")];
  $("steps").append(make("div", { className: "step" }, make("span", { textContent: label }), make("div", {}, less, value, more)));
  STEPS.find((s) => s[0] === key).refresh = () => {
    value.value = home[key];
    less.disabled = home[key] <= min;
    more.disabled = home[key] >= max;
  };
}
for (const a of AMENITIES) {
  const input = make("input", { type: "checkbox", name: "amenities", value: a, checked: ["wifi", "kitchen", "washer"].includes(a) });
  $("amenities").append(make("label", {}, input, make("span", { textContent: a === "tv" ? "TV" : a === "wifi" ? "Wi-Fi" : capital(a) })));
}
const groups = [["Bordeaux", true], ["Around Bordeaux", false]];
for (const [label, inside] of groups) {
  const names = Object.keys(info.areas).filter((a) => info.bordeaux_districts.includes(a) === inside).sort((a, b) => a.localeCompare(b, "fr"));
  form.area.append(make("optgroup", { label }, ...names.map((a) => new Option(nice(a), a))));
}
form.area.value = "Chartrons - Grand Parc - Jardin Public";

const KINDS = {
  "Entire rental unit": "Flat", "Entire condo": "Condominium", "Entire home": "House", "Entire townhouse": "Townhouse", "Entire loft": "Loft",
  "Entire villa": "Villa", "Entire guesthouse": "Guesthouse", "Entire guest suite": "Guest suite", "Private room in rental unit": "Room in a flat",
  "Private room in condo": "Room in a condominium", "Private room in home": "Room in a house", "Private room in townhouse": "Room in a townhouse",
  "Private room in bed and breakfast": "Room in a bed and breakfast", "Room in hotel": "Room in a hotel", Other: "Another kind",
};
function listKinds() {
  const whole = form.room_type.value === "Entire home/apt";
  const kinds = info.property_types.filter((t) => t === "Other" || t.startsWith("Entire") === whole);
  form.property_type.replaceChildren(...kinds.map((t) => new Option(KINDS[t] ?? t, t)));
  form.property_type.value = whole ? "Entire rental unit" : "Private room in rental unit";
  $("shared").hidden = whole;
  form.shared_bathroom.checked = !whole;
}
form.addEventListener("change", (e) => {
  if (e.target.name === "room_type") listKinds();
  update();
});

// map
const shapes = map.areas.map((a) => ({ ...a, shape: svg("path", { d: a.path, "fill-rule": "evenodd" }), label: svg("text", { x: a.center[0], y: a.center[1] }) }));
$("map").append(...shapes.map((a) => a.shape), ...shapes.map((a) => a.label));
for (const a of shapes) {
  a.shape.onclick = () => {
    form.area.value = a.name;
    update();
  };
  a.shape.onpointermove = (e) => {
    const tip = $("tip");
    tip.textContent = `${nice(a.name)}, ${euros(a.price)}`;
    tip.hidden = false;
    tip.style.left = `${Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8)}px`;
    tip.style.top = `${e.clientY + 16}px`;
  };
  a.shape.onpointerleave = () => ($("tip").hidden = true);
  a.box = a.shape.getBBox();
}
const edges = (list) => {
  const [x, y] = [Math.min(...list.map((a) => a.box.x)), Math.min(...list.map((a) => a.box.y))];
  const [right, bottom] = [Math.max(...list.map((a) => a.box.x + a.box.width)), Math.max(...list.map((a) => a.box.y + a.box.height))];
  const pad = (right - x) * 0.02;
  return [x - pad, y - pad, right - x + 2 * pad, bottom - y + 2 * pad];
};
const VIEWS = { all: edges(shapes), city: edges(shapes.filter((a) => a.bordeaux)) };
let view = "all";
function placeLabels() {
  const [left, top, width, height] = VIEWS[view];
  const box = $("map").getBoundingClientRect();
  const pixel = Math.max(width / box.width, height / box.height); // size of one pixel on the map
  // the biggest areas first, and never two prices on top of each other
  const placed = [];
  for (const a of [...shapes].sort((p, q) => q.box.width - p.box.width)) {
    const [x, y] = a.center.map((c) => c / pixel);
    const inside = Math.abs(x - (left + width / 2) / pixel) < box.width / 2 - 24 && Math.abs(y - (top + height / 2) / pixel) < box.height / 2 - 12;
    const free = inside && a.box.width / pixel > 44 && a.box.height / pixel > 28 && !placed.some((p) => Math.abs(p[0] - x) < 46 && Math.abs(p[1] - y) < 18);
    if (free) placed.push([x, y]);
    a.label.setAttribute("font-size", 13 * pixel);
    a.label.style.display = free ? "" : "none";
  }
}
function zoom(name) {
  view = name;
  $("map").setAttribute("viewBox", VIEWS[name].join(" "));
  for (const b of document.querySelectorAll("[data-zoom]")) b.ariaPressed = String(b.dataset.zoom === name);
  placeLabels();
}
for (const b of document.querySelectorAll("[data-zoom]")) b.onclick = () => zoom(b.dataset.zoom);
new ResizeObserver(placeLabels).observe($("map"));
document.querySelector(".legend i").style.background = `linear-gradient(90deg, ${RAMP.join(", ")})`;

// answers
function update() {
  const listing = {
    ...home, area: form.area.value, room_type: form.room_type.value, property_type: form.property_type.value,
    shared_bathroom: form.shared_bathroom.checked && !$("shared").hidden, minimum_nights: Number(form.minimum_nights.value),
    amenities: [...form.querySelectorAll("[name=amenities]:checked")].map((i) => i.value),
  };
  for (const s of STEPS) s.refresh();
  const answer = model.estimate(listing);
  $("plaque").textContent = nice(listing.area);
  $("price").textContent = euros(answer.price);
  $("range").textContent = `Between ${euros(answer.low)} and ${euros(answer.high)} for most homes like this one.`;

  for (const a of shapes) a.price = model.price({ ...listing, area: a.name });
  const prices = shapes.map((a) => a.price);
  const [low, high] = [Math.min(...prices), Math.max(...prices)];
  for (const a of shapes) {
    const share = (a.price - low) / (high - low || 1);
    a.shape.setAttribute("fill", color(share));
    a.shape.classList.toggle("on", a.name === listing.area);
    a.label.textContent = euros(a.price);
    a.label.setAttribute("fill", share > 0.45 ? "#fff" : "#17202e");
  }
  // the chosen area goes on top, to keep its whole outline visible
  $("map").insertBefore(shapes.find((a) => a.name === listing.area).shape, shapes[0].label);
  [$("low").textContent, $("high").textContent] = [euros(low), euros(high)];
  $("prices").tBodies[0].replaceChildren(...[...shapes].sort((a, b) => b.price - a.price)
    .map((a) => make("tr", {}, make("td", { textContent: nice(a.name) }), make("td", { textContent: euros(a.price) }))));

  explain(answer, listing.amenities);
  showRule(listing, answer.price);
}

// "No TV" is clearer than "TV" when the home has none
const missing = (feature, chosen) => {
  const name = AMENITIES.find((a) => a === feature.toLowerCase());
  return name && !chosen.includes(name) ? `No ${feature === "TV" ? feature : name}` : feature;
};
function explain({ starting_price, price, effects }, chosen) {
  $("start").textContent = `The model starts from ${euros(starting_price)}, its average answer, and arrives at ${euros(price)}.`;
  const shown = effects.filter((e) => Math.abs(e.percent) >= 0.5).slice(0, 9);
  const longest = Math.max(...shown.map((e) => Math.abs(e.percent)));
  $("effects").replaceChildren(...shown.map((e) => {
    const [up, size] = [e.percent > 0, (Math.abs(e.percent) / longest) * 28];
    const bar = make("i");
    bar.style.cssText = `width:${size}%;${up ? "left" : "right"}:50%;background:var(--${up ? "up" : "down"});border-radius:${up ? "0 4px 4px 0" : "4px 0 0 4px"}`;
    const text = make("b", { textContent: `${up ? "+" : "−"}${Math.abs(e.percent).toFixed(0)}%` });
    text.style.cssText = `${up ? "left" : "right"}:calc(${50 + size}% + 7px)`;
    return make("li", {}, make("span", { textContent: missing(e.feature, chosen) }), make("div", { className: "track" }, bar, text));
  }));
}

// same rule as api/market.py
const SOURCE = "https://www.bordeaux.fr/le-mag/seance-du-8-juillet-2025-la-location-saisonniere-limitee-a-90-jours-pour-soutenir-le";
$("source").href = SOURCE;
let last;
function showRule(listing = last.listing, price = last.price) {
  last = { listing, price };
  const nights = Number($("nights").value);
  const city = info.bordeaux_districts.includes(listing.area);
  const limit = listing.room_type !== "Entire home/apt" ? null : city ? 90 : 120;
  const allowed = limit === null ? nights : Math.min(nights, limit);
  $("nights-value").value = nights;
  $("asked-label").textContent = `${nights} nights at ${euros(price)}`;
  $("asked").textContent = euros(nights * Math.round(price));
  $("allowed-label").textContent = limit === null ? "No limit for a room" : `With the limit of ${limit} nights`;
  $("allowed").textContent = euros(allowed * Math.round(price));
  $("rule").textContent = limit === null ? "The limit does not apply to a room rented by a host who stays in the home."
    : city ? "" : `${nice(listing.area)} is outside the city, so the national limit of 120 nights is used. A town can lower it.`;
}
$("nights").oninput = () => showRule();

// search
const state = { scores: null, sentence: "", data: null };
const getData = () => (state.data ??= Promise.all([
  json("data/listings.json"), json("data/search.json"),
  fetch("data/example_scores.bin").then((r) => r.arrayBuffer()).then((b) => new Int16Array(b)),
]).then(([listings, search, scores]) => ({ listings, search, scores })));

for (let n = 1; n <= 16; n++) $("guests").append(new Option(n === 1 ? "Any" : `${n} or more`, n));
$("max").oninput = $("guests").onchange = show;

async function show() {
  const max = Number($("max").value);
  $("max-value").value = max === 500 ? "No limit" : euros(max);
  if (!state.scores) return;
  const { listings: l } = await getData();
  const guests = Number($("guests").value);
  const best = l.id.map((_, i) => i).filter((i) => l.photo[i] && l.guests[i] >= guests && (max === 500 || l.price[i] <= max))
    .sort((a, b) => state.scores[b] - state.scores[a]).slice(0, 12);
  $("found").textContent = best.length ? `Best matches for “${state.sentence}”` : "No listing fits these filters. Raise the price or lower the number of guests.";
  $("photos").replaceChildren(...best.map((i) => {
    // the address with "im" gives a small version of the photo
    const src = l.photo[i].startsWith("http") ? l.photo[i] : `${l.photo_address}im/${l.photo[i]}?im_w=480`;
    const photo = make("img", { src, alt: "", loading: "lazy", referrerPolicy: "no-referrer" });
    photo.onerror = () => photo.remove();
    return make("a", { href: `https://www.airbnb.com/rooms/${l.id[i]}`, target: "_blank", rel: "noopener" },
      make("figure", {}, photo), make("b", { textContent: l.name[i] || "Listing without a name" }),
      make("small", { textContent: `${euros(l.price[i])} a night, ${l.guests[i]} ${l.guests[i] === 1 ? "guest" : "guests"}` }),
      make("small", { textContent: nice(l.area[i]) }));
  }));
}

async function showExample(k) {
  const { search, scores } = await getData();
  state.sentence = search.examples[k];
  state.scores = scores.subarray(k * search.listings, (k + 1) * search.listings);
  [...$("examples").children].forEach((b, i) => (b.ariaPressed = String(i === k)));
  show();
}

let photos;
$("query").onsubmit = async (e) => {
  e.preventDefault();
  const sentence = $("sentence").value.trim();
  if (!sentence) return $("sentence").focus();
  const [button, status, progress] = [e.submitter ?? $("query").querySelector("button"), $("status"), $("progress")];
  button.disabled = true;
  try {
    const { search } = await getData();
    const known = search.examples.indexOf(sentence);
    if (known >= 0) return await showExample(known);
    status.textContent = "Loading the model.";
    const mega = (n) => Math.round(n / 1e6);
    photos ??= fetch("data/photos.bin").then((r) => r.arrayBuffer()).then((b) => new Int8Array(b));
    const encode = await loadEncoder((done, total) => {
      progress.hidden = done >= total;
      progress.value = done / total;
      status.textContent = done < total ? `Downloading the model, ${mega(done)} of ${mega(total)} MB. This happens only once.` : "Starting the model.";
    });
    status.textContent = "Searching the photos.";
    state.scores = comparePhotos(await encode(sentence), await photos, search.photo_scale);
    state.sentence = sentence;
    [...$("examples").children].forEach((b) => (b.ariaPressed = "false"));
    status.textContent = "The model is ready, you can try other sentences. Your own sentences are compared with the photos only.";
    await show();
  } catch (error) {
    console.error(error);
    photos = undefined;
    status.textContent = "The model could not be loaded. Check your connection and search again, or use the examples below.";
  } finally {
    progress.hidden = true;
    button.disabled = false;
  }
};

listKinds();
zoom("all");
update();
show();
// the listings are only downloaded when the visitor gets close to the search
new IntersectionObserver(async (seen, observer) => {
  if (!seen.some((s) => s.isIntersecting)) return;
  observer.disconnect();
  const { search } = await getData();
  $("examples").append(...search.examples.map((text, k) => make("button", { type: "button", textContent: text, ariaPressed: "false", onclick: () => showExample(k) })));
  if (!state.scores) showExample(0);
}, { rootMargin: "600px" }).observe($("search"));
