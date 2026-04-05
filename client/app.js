"use strict";

// ---------------------------------------------------------------- configuration
// Where the API is. The page is normally served by the API itself, so the paths are relative ("/predict") and this is empty.
// To serve the page from somewhere else, set <meta name="api-base" content="http://127.0.0.1:8000"> in index.html (see README).
const API_BASE = (document.querySelector('meta[name="api-base"]') || {}).content || "";
const TIMEOUT_MS = 10000;                     // give up on a request after 10 seconds
const FEW_HOMES_ABOVE = 6;                    // 99.3% of the training homes have 6 or fewer bedrooms and bathrooms
const CAUTION_FROM_LAKH = 200;                // the under-estimate was measured from 300 lakh; the warning starts lower on purpose
const UNREACHABLE = "The estimate service could not be reached. Check that it is running and try again.";

// ---------------------------------------------------------------- small pure functions (no DOM): you can call them in the console
const decimals = (digits) => new Intl.NumberFormat("en-IN", { maximumFractionDigits: digits });

/** Below 100 lakh (after rounding to one decimal) a price is shown in lakh, from 100 lakh up in crore. */
function usesCrore(lakh) {
  return Math.round(lakh * 10) / 10 >= 100;
}

/** 97.4 -> "₹ 97.4 lakh", 48 -> "₹ 48 lakh", 100 -> "₹ 1 crore", 125 -> "₹ 1.25 crore", 2340 -> "₹ 23.4 crore" */
function formatPrice(lakh) {
  if (!usesCrore(lakh)) {
    return `₹ ${decimals(1).format(Math.round(lakh * 10) / 10)} lakh`;          // maximumFractionDigits drops a trailing .0
  }
  return `₹ ${decimals(2).format(lakh / 100)} crore`;
}

/** The error was measured relative to the real price, so the real price is within estimate / (1 + e) to estimate / (1 - e). */
function typicalRange(estimateLakh, typicalErrorPercent) {
  const e = typicalErrorPercent / 100;
  if (!(e >= 0 && e < 1)) return null;
  return { low: Math.round(estimateLakh / (1 + e)), high: Math.round(estimateLakh / (1 - e)) };
}

/** The range uses the unit of the headline: (97.4, {86, 112}) -> "86–112 lakh"; (125, {111, 143}) -> "1.11–1.43 crore", same decimals as the price. */
function formatRange(range, estimateLakh) {
  if (usesCrore(estimateLakh)) {
    return `${decimals(2).format(range.low / 100)}–${decimals(2).format(range.high / 100)} crore`;
  }
  return `${decimals(0).format(range.low)}–${decimals(0).format(range.high)} lakh`;
}

function describeError(locationType, typicalErrorPercent) {
  const kind = locationType === "named" ? "named" : "general";
  return `In testing, half of our estimates for ${kind} locations were within ${decimals(1).format(typicalErrorPercent)}% of the real price.`;
}

const plural = (count, word) => `${decimals(0).format(count)} ${word}${count === 1 ? "" : "s"}`;

// ---------------------------------------------------------------- page elements
const form = document.getElementById("estimate-form");
const els = {
  location: document.getElementById("location"),
  area: document.getElementById("area"),
  bedrooms: document.getElementById("bedrooms"),
  bathrooms: document.getElementById("bathrooms"),
};
const submitButton = document.getElementById("submit");
const output = document.getElementById("output");
const roomsHint = document.getElementById("rooms-hint");
const locationsStatus = document.getElementById("locations-status");

/** Every piece of text goes in with textContent (never as HTML): the typed location is echoed back and must stay text. */
function add(parent, tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  parent.append(node);
  return node;
}

// ---------------------------------------------------------------- talking to the API
/** fetch with a timeout. Returns {status, data}; data is null when the body is not JSON. Throws on a network error, a timeout or an abort. */
async function api(path, options, controller) {
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const response = await fetch(API_BASE + path, { ...options, signal: controller.signal });
    let data = null;
    try { data = await response.json(); } catch { /* not JSON */ }
    return { status: response.status, data };
  } finally {
    clearTimeout(timer);
  }
}

/** Fetched once, when the page loads. If it fails the form still works: the person just gets no suggestions. */
async function loadLocations() {
  try {
    const { status, data } = await api("/locations", {}, new AbortController());
    if (status !== 200 || !Array.isArray(data.locations)) throw new Error("bad response");
    const list = document.createDocumentFragment();
    for (const name of data.locations) {
      if (name === "other") continue;                      // "other" is the fallback category, not a place to pick
      const option = document.createElement("option");
      option.value = name;
      list.append(option);
    }
    document.getElementById("locations").append(list);
  } catch {
    locationsStatus.textContent = "Suggestions could not be loaded. You can still type a place name.";
    locationsStatus.hidden = false;
  }
}

// ---------------------------------------------------------------- reading the form: types only, the server decides what is valid
function failure(field, message) {
  return { field, error: message };
}

function readForm() {
  const area = els.area.valueAsNumber;                    // NaN when empty or not a number (Number("") would give 0)
  const bhk = els.bedrooms.valueAsNumber;
  const bath = els.bathrooms.valueAsNumber;
  if (!Number.isFinite(area)) return failure(els.area, "Enter the area in square feet as a number, for example 1200.");
  if (!Number.isFinite(bhk)) return failure(els.bedrooms, "Enter the number of bedrooms as a number, for example 2.");
  if (!Number.isInteger(bhk)) return failure(els.bedrooms, "Bedrooms must be a whole number.");
  if (!Number.isFinite(bath)) return failure(els.bathrooms, "Enter the number of bathrooms as a number, for example 2.");
  if (!Number.isInteger(bath)) return failure(els.bathrooms, "Bathrooms must be a whole number.");
  return { body: { location: els.location.value.trim(), total_sqft: area, bath, bhk } };
}

function isEstimate(data) {
  return data !== null && typeof data === "object"
    && typeof data.estimate_lakh === "number" && typeof data.typical_error_percent === "number"
    && typeof data.location_used === "string" && (data.location_type === "named" || data.location_type === "other");
}

// ---------------------------------------------------------------- showing results and errors
function showResult(data, sent) {
  output.className = "output";
  output.replaceChildren();

  add(output, "h2", "Estimated price");
  add(output, "p", formatPrice(data.estimate_lakh), "price");

  const range = typicalRange(data.estimate_lakh, data.typical_error_percent);
  if (range) {
    add(output, "p", `Typical range: ${formatRange(range, data.estimate_lakh)}`, "range");
    add(output, "p", "A typical range, not a guarantee: in testing, the real price fell outside a range like this about half of the time.", "small");
  }
  add(output, "p", describeError(data.location_type, data.typical_error_percent));

  if (data.location_type === "other") {
    add(output, "p", `“${sent.location}” is not in our list of places, so we used the general Bengaluru estimate (the category “${data.location_used}”).`);
  } else {
    add(output, "p", `Location used: ${data.location_used}`);
  }
  add(output, "p", `For: ${plural(sent.bhk, "bedroom")}, ${plural(sent.bath, "bathroom")}, ${decimals(2).format(sent.total_sqft)} sqft.`, "small");

  if (data.estimate_lakh >= CAUTION_FROM_LAKH) {
    add(output, "p", "Caution: our model tended to under-estimate expensive homes (measured for homes of 300 lakh and above), so the real price may be higher.", "caution");
  }
  output.focus();                                          // keyboard and screen-reader users land on the result
}

function showError(message, field) {
  output.className = "output is-error";
  output.replaceChildren();
  add(output, "p", message);
  if (field) field.setAttribute("aria-invalid", "true");
  output.focus();
}

function setBusy(busy) {
  submitButton.disabled = busy;
  submitButton.textContent = busy ? "Estimating…" : "Estimate price";
}

// ---------------------------------------------------------------- submitting
let latest = 0;                                            // number of the newest request; older answers are ignored
let controller = null;

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  for (const field of Object.values(els)) field.removeAttribute("aria-invalid");

  const request = readForm();
  if (request.error) {
    showError(request.error, request.field);
    return;
  }

  if (controller) controller.abort();                      // a newer request cancels the older one
  controller = new AbortController();
  const mine = ++latest;
  output.replaceChildren();
  output.className = "output";
  setBusy(true);

  try {
    const { status, data } = await api("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request.body),                  // total_sqft, bath and bhk are real numbers, not strings
    }, controller);
    if (mine !== latest) return;                           // a newer request exists: do not overwrite its result
    if (status === 200 && isEstimate(data)) {
      showResult(data, request.body);
    } else if (status === 422 && data && typeof data.detail === "string") {
      showError(data.detail);                              // the server's sentence, verbatim
    } else {
      showError(UNREACHABLE);                              // a 500 looks like a network error to the browser anyway
    }
  } catch {
    if (mine === latest) showError(UNREACHABLE);           // network error, timeout
  } finally {
    if (mine === latest) setBusy(false);
  }
});

// ---------------------------------------------------------------- the gentle hint for rare room counts
function updateRoomsHint() {
  const rare = els.bedrooms.valueAsNumber > FEW_HOMES_ABOVE || els.bathrooms.valueAsNumber > FEW_HOMES_ABOVE;
  roomsHint.textContent = `More than ${FEW_HOMES_ABOVE} bedrooms or bathrooms: few homes in our data; estimates are less reliable.`;
  roomsHint.hidden = !rare;
}
els.bedrooms.addEventListener("input", updateRoomsHint);
els.bathrooms.addEventListener("input", updateRoomsHint);
for (const field of Object.values(els)) field.addEventListener("input", () => field.removeAttribute("aria-invalid"));

loadLocations();
