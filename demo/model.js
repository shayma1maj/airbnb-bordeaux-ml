// The price model of the API, read from the same file and computed in the browser.
// tests/test_demo.py checks that both give the same prices.

const CENTER = [44.8425, -0.5743]; // Place de la Comédie
export const AMENITIES = ["wifi", "kitchen", "parking", "air conditioning", "washer", "dishwasher", "pool", "balcony",
  "elevator", "workspace", "tv", "self check-in"];
const LABELS = {
  accommodates: "Capacity", bedrooms: "Bedrooms", beds: "Beds", beds_per_guest: "Beds", bathrooms: "Bathrooms",
  shared_bathroom: "Bathrooms", minimum_nights: "Minimum stay", latitude: "Location", longitude: "Location",
  distance_to_center: "Location", area: "Location", n_amenities: "Number of amenities", room_type: "Type of place",
  property_type: "Type of place", tv: "TV",
};

function distanceToCenter(lat, lon) {
  const [la1, lo1, la2, lo2] = [lat, lon, ...CENTER].map((d) => (d * Math.PI) / 180);
  const a = Math.sin((la2 - la1) / 2) ** 2 + Math.cos(la1) * Math.cos(la2) * Math.sin((lo2 - lo1) / 2) ** 2;
  return 6371 * 2 * Math.asin(Math.sqrt(a));
}

function sizeGroup(roomType, guests) {
  if (roomType === "Private room") return "private room";
  return guests <= 2 ? "1 to 2 guests" : guests <= 4 ? "3 to 4 guests" : "5 guests or more";
}

export class PriceModel {
  constructor(file, info) {
    const learner = file.learner;
    this.info = info;
    this.base = Number(String(learner.learner_model_param.base_score).replace(/[[\]]/g, ""));
    this.trees = learner.gradient_booster.model.trees.map((t) => ({
      left: t.left_children, right: t.right_children, feature: t.split_indices, cover: t.sum_hessian,
      value: Float32Array.from(t.split_conditions), // XGBoost works with 32 bits
    }));
    // average answer of the model, the starting point of the explanation
    this.start = this.base + this.trees.reduce((sum, t) => sum + average(t, 0), 0);
  }

  row(listing) {
    const [lat, lon] = this.info.areas[listing.area];
    const amenities = listing.amenities || [];
    const values = {
      accommodates: listing.accommodates, bedrooms: listing.bedrooms, beds: listing.beds, bathrooms: listing.bathrooms,
      shared_bathroom: Number(Boolean(listing.shared_bathroom)), beds_per_guest: listing.beds / listing.accommodates,
      minimum_nights: listing.minimum_nights, latitude: lat, longitude: lon, distance_to_center: distanceToCenter(lat, lon),
      n_amenities: Math.max(this.info.typical_n_amenities, amenities.length),
    };
    for (const a of AMENITIES) values[a] = Number(amenities.includes(a));
    return Float32Array.from(this.info.columns, (c) => {
      const cut = c.indexOf("=");
      return cut < 0 ? values[c] : Number(listing[c.slice(0, cut)] === c.slice(cut + 1));
    });
  }

  logPrice(x) {
    let sum = this.base;
    for (const t of this.trees) {
      let n = 0;
      while (t.left[n] !== -1) n = x[t.feature[n]] < t.value[n] ? t.left[n] : t.right[n];
      sum += t.value[n];
    }
    return sum;
  }

  price(listing) {
    return Math.exp(this.logPrice(this.row(listing)));
  }

  estimate(listing) {
    const x = this.row(listing);
    const log = this.logPrice(x);
    const [low, high] = this.info.range_log[sizeGroup(listing.room_type, listing.accommodates)];
    const parts = new Float64Array(x.length);
    for (const t of this.trees) shapley(t, x, parts);
    const groups = new Map();
    this.info.columns.forEach((c, i) => {
      const name = c.split("=")[0];
      const label = LABELS[name] || name[0].toUpperCase() + name.slice(1);
      groups.set(label, (groups.get(label) || 0) + parts[i]);
    });
    return {
      price: Math.exp(log), low: Math.exp(log + low), high: Math.exp(log + high), starting_price: Math.exp(this.start),
      effects: [...groups].sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
        .map(([feature, v]) => ({ feature, percent: (Math.exp(v) - 1) * 100 })),
    };
  }
}

function average(t, n) {
  if (t.left[n] === -1) return t.value[n];
  const [l, r] = [t.left[n], t.right[n]];
  return (average(t, l) * t.cover[l] + average(t, r) * t.cover[r]) / t.cover[n];
}

// Shapley values of one tree, the TreeSHAP algorithm of Lundberg et al. (2018), also used by XGBoost.
// A path is the list of features met so far, with the share of listings that go the same way when the feature
// is unknown (zero), when it is known (one), and the weight of each number of known features.
function shapley(t, x, out) {
  const visit = (n, path, zero, one, feature) => {
    path = extend(path, zero, one, feature);
    if (t.left[n] === -1) {
      for (let i = 1; i < path.length; i++) {
        const w = unwind(path, i).reduce((s, p) => s + p.weight, 0);
        out[path[i].feature] += w * (path[i].one - path[i].zero) * t.value[n];
      }
      return;
    }
    const f = t.feature[n];
    const [hot, cold] = x[f] < t.value[n] ? [t.left[n], t.right[n]] : [t.right[n], t.left[n]];
    let [z, o] = [1, 1];
    const seen = path.findIndex((p) => p.feature === f);
    if (seen > 0) {
      ({ zero: z, one: o } = path[seen]);
      path = unwind(path, seen);
    }
    visit(hot, path, (z * t.cover[hot]) / t.cover[n], o, f);
    visit(cold, path, (z * t.cover[cold]) / t.cover[n], 0, f);
  };
  visit(0, [], 1, 1, -1);
}

function extend(path, zero, one, feature) {
  const p = path.map((e) => ({ ...e }));
  const l = p.length;
  p.push({ feature, zero, one, weight: l === 0 ? 1 : 0 });
  for (let i = l - 1; i >= 0; i--) {
    p[i + 1].weight += (one * p[i].weight * (i + 1)) / (l + 1);
    p[i].weight = (zero * p[i].weight * (l - i)) / (l + 1);
  }
  return p;
}

function unwind(path, i) {
  const p = path.map((e) => ({ ...e }));
  const l = p.length - 1;
  const { zero, one } = p[i];
  let next = p[l].weight;
  for (let j = l - 1; j >= 0; j--) {
    if (one !== 0) {
      const before = p[j].weight;
      p[j].weight = (next * (l + 1)) / ((j + 1) * one);
      next = before - (p[j].weight * zero * (l - j)) / (l + 1);
    } else {
      p[j].weight = (p[j].weight * (l + 1)) / (zero * (l - j));
    }
  }
  for (let j = i; j < l; j++) Object.assign(p[j], { feature: p[j + 1].feature, zero: p[j + 1].zero, one: p[j + 1].one });
  p.pop();
  return p;
}
