"use strict";
// Everything that comes from the archive, the model or the visitor is put in the page as text
// (textContent), never as HTML.

const $ = (id) => document.getElementById(id);

function el(tag, options = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(options)) {
    if (key === "click") node.addEventListener("click", value);
    else if (key === "class") node.className = value;
    else node[key] = value;
  }
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

const state = { info: null, photo: null, run: null, source: null, following: true, turn: 0,
  drawn: 0 };

async function post(path, body, raw = false) {
  const answer = await fetch(path, { method: "POST", headers: { "X-Arxives": "1" },
    body: raw ? body : JSON.stringify(body) });
  const found = await answer.json().catch(() => ({ error: "no answer from the site" }));
  if (found.error) throw new Error(found.error);
  return found;
}

// ---- words ------------------------------------------------------------------------------------
const bare = (name) => String(name).replace(/ \(\d+( km)?\)$/, "");

function describe(action) {
  if (!action) return "Writes something that is not a usable action";
  switch (action.action) {
    case "search": return `Searches “${action.query || ""}”` +
      (action.from || action.to ? ` (${action.from || ""}–${action.to || ""})` : "");
    case "similar":
      if (action.part) return `Looks at a part of the photo: ${action.part}`;
      return action.query ? `Looks for photos like this one + “${action.query}”`
        : "Looks for photos like this one";
    case "part": return `Looks at a part of the photo: ${action.name || ""}`;
    case "like": return `Looks for photos like this one + “${action.query || ""}”`;
    case "open": return `Opens the page: ${action.entry || ""}`;
    case "find": return `Looks for both: ${action.entry || "?"} + ${action.other || "?"}`;
    case "compare": return `Compares: ${[].concat(action.entries || []).join(", ")}`;
    case "read_text": return "Reads the text in the photo";
    case "answer": return `Answers: ${action.entry || ""}`;
    default: return "Tries something that the archive does not know";
  }
}

// ---- pieces of a page -------------------------------------------------------------------------
function entryLink(name) {
  return el("a", { class: "entry", href: "#", textContent: name,
    click: (e) => { e.preventDefault(); byHand({ action: "open", entry: bare(name) }); } });
}

function listed(names) {
  return names.flatMap((name, i) => (i ? [", ", entryLink(name)] : [entryLink(name)]));
}

function picture(id, alt = "") {
  return el("img", { src: `photo/${Number(id)}`, alt, loading: "lazy" });
}

function card(p) {
  const about = [p.when, p.text].filter(Boolean).join(" · ");
  return el("div", { class: "card" }, picture(p.photo, p.text || "Photo from the archive"),
    el("p", { class: "who" }, ...(p.who.length ? listed(p.who.slice(0, 3)) : ["no names"])),
    el("p", { textContent: about }),
    el("button", { type: "button", textContent: "Use this photo",
      click: () => choose(p.photo) }));
}

const grid = (photos) => el("div", { class: "grid" }, ...photos.map(card));

function deadEnd(title, text, names = []) {
  return el("div", { class: "dead-end" }, title,
    text ? el("p", { textContent: text }) : null,
    names.length ? el("p", {}, "Did you mean ", ...listed(names), "?") : null);
}

function heading(request) {
  if (request.action === "search") return `Results for “${request.query || ""}”`;
  if (request.action === "find") return `${request.entry} and ${request.other} together`;
  if (request.action === "compare") return "Side by side";
  if (request.action === "read_text") return "Text in the photo";
  if (request.part) return `Photos that look like this part: ${request.part}`;
  return request.query ? `Photos like this one, with “${request.query}”`
    : "Photos that look like this one";
}

function entryPage(r) {
  const seen = { with: "seen with", places: "seen in", themes: "themes", years: "years" };
  const rows = Object.entries(r.facts).map(([k, v]) => [k, listed(v)]);
  for (const [key, label] of Object.entries(seen)) {
    const names = r.seen[key];
    if (names) rows.push([label, key === "years" ? names : listed(names)]);
  }
  if (r.nearby && r.nearby.length) rows.push(["nearby", listed(r.nearby)]);
  const other = el("input", { type: "text", placeholder: "another entry",
    ariaLabel: "Another entry" });
  const together = el("form", { class: "together" }, other,
    el("button", { type: "submit", textContent: "Find both together" }),
    el("button", { type: "button", textContent: "Compare with the photo", class: "photo-tool",
      disabled: state.photo === null, click: () => byHand({ action: "compare",
        entries: [r.entry, other.value].filter(Boolean) }) }));
  together.addEventListener("submit", (e) => {
    e.preventDefault();
    if (other.value.trim()) byHand({ action: "find", entry: r.entry, other: other.value });
  });
  return [
    el("h1", {}, r.entry, el("small", {
      textContent: `${r.n_photos} photo${r.n_photos === 1 ? "" : "s"}` })),
    rows.length ? el("dl", { class: "facts" }, ...rows.flatMap(([k, v]) =>
      [el("dt", { textContent: k }), el("dd", {}, ...v)])) : el("p", {}, "No facts here."),
    together, grid(r.photos),
  ];
}

function show(request, result) {
  let content;
  if (result.error) {
    const [message, names] = result.error.split(/Similar names: /);
    content = [deadEnd("Dead end", message, names ? names.split(", ") : [])];
  } else if (result.facts) {
    content = entryPage(result);
  } else {
    const photos = result.photos || [];
    const fit = Object.entries(result.fit || {}).filter(([, names]) => names.length);
    const main = el("div", {},
      result.say ? el("p", { class: "say", textContent: result.say }) : null,
      photos.length ? grid(photos) : null,
      !photos.length && !result.say ? el("p", { textContent: "Nothing found." }) : null);
    const side = [];
    if (fit.length) {
      side.push(el("h2", { textContent: "What fits best" }));
      for (const [kind, names] of fit) {
        side.push(el("h3", { textContent: kind }));
        side.push(...names.map((n) => el("p", {}, kind === "years" ? n : entryLink(n))));
      }
    } else if (result.entries && result.entries.length) {
      side.push(el("h2", { textContent: "Pages with a similar name" }));
      side.push(...result.entries.map((n) => el("p", {}, entryLink(n))));
    }
    content = [el("h1", { textContent: heading(request) }), side.length
      ? el("div", { class: "with-side" }, main, el("div", { class: "fit" }, ...side)) : main];
  }
  $("page").replaceChildren(...content);
  $("page").scrollTop = 0;
}

function fillBar(request) {
  const text = { search: request.query, open: request.entry, find:
    `${request.entry || ""} + ${request.other || ""}`, compare:
    [].concat(request.entries || []).join(", "), similar: request.query || request.part,
    part: request.name, like: request.query }[request.action];
  $("query").value = text || "";
  $("from").value = request.from || "";
  $("to").value = request.to || "";
  $("mini").hidden = state.photo === null ||
    !["similar", "part", "like", "read_text", "compare"].includes(request.action);
}

function welcome() {
  const { info } = state;
  fillBar({});
  const demo = info.demo.length ? [
    el("h2", { textContent: "Try one of these" }),
    el("p", { class: "demo-note", textContent: "Demo questions, made for this archive. Their " +
      "photos are not in it. They are no benchmark." }),
    el("div", { class: "grid" }, ...info.demo.map((d) => el("button", { class: "demo card",
      type: "button", click: () => { choose(d.photo); $("request").value = d.question; } },
    picture(d.photo, "Photo of the question"), el("span", { textContent: d.question })))),
  ] : [];
  $("page").replaceChildren(el("div", { class: "welcome" },
    el("h1", { textContent: info.title }),
    el("p", { textContent: `${info.photos.toLocaleString("en")} photos and ` +
      `${info.entries.toLocaleString("en")} pages of people, places and more` })), ...demo);
}

// ---- by hand ----------------------------------------------------------------------------------
async function byHand(request) {
  leave();
  fillBar(request);
  try {
    const found = await post("api/step", { ...request, photo: state.photo });
    show(request, found.result);
  } catch (error) {
    $("page").replaceChildren(deadEnd("This did not work", error.message));
  }
}

function leave() { // a person takes over: the page no longer jumps with the model
  if (!state.run) return;
  state.following = false;
  $("follow").hidden = false;
}

function choose(photo) {
  state.photo = photo;
  const none = photo === null;
  $("chosen").replaceChildren(none ? el("p", { textContent: "No photo chosen." })
    : picture(photo, "The chosen photo"));
  $("clear").hidden = none;
  $("untrained").hidden = !none;
  $("mini").hidden = true;
  if (!none) $("mini").src = `photo/${Number(photo)}`;
  document.querySelectorAll(".photo-tool").forEach((b) => { b.disabled = none; });
}

// ---- the model --------------------------------------------------------------------------------
async function ask(event) {
  event.preventDefault();
  const text = $("request").value.trim();
  if (!text || state.run) return;
  $("steps").replaceChildren();
  $("answer").hidden = true;
  $("progress").hidden = false;
  Object.assign(state, { following: true, turn: 0, steps: {} });
  $("follow").hidden = true;
  try {
    const most = Number($("most").value) || 8;
    const { run } = await post("api/ask", { text, photo: state.photo, max_actions: most });
    state.run = run;
    running(true);
    state.source = new EventSource(`api/events/${encodeURIComponent(run)}`);
    state.source.onmessage = (message) => hear(JSON.parse(message.data));
    state.source.onerror = () => {
      if (state.source && state.source.readyState === EventSource.CLOSED) finish("Lost");
    };
  } catch (error) {
    $("state").textContent = error.message;
  }
}

function running(on) {
  $("go").disabled = on;
  $("stop").hidden = !on;
  $("search").classList.toggle("busy", on);
}

function finish(words) {
  if (words) $("state").textContent = words;
  if (state.source) state.source.close();
  state.source = state.run = null;
  $("follow").hidden = true;
  running(false);
}

function view(step) { // shows what the model saw in one step
  if (!step.result) return;
  fillBar(step.request);
  show(step.request, step.result);
}

function addStep(event) {
  const title = el("button", { type: "button", textContent: describe(event.action) });
  const raw = el("pre", { textContent: event.raw });
  const read = el("pre", { hidden: true });
  const item = el("li", { class: "now" }, title,
    el("details", {}, el("summary", { textContent: "What it wrote and read" }), raw, read));
  const step = { item, read };
  title.addEventListener("click", () => { if (step.result) { leave(); view(step); } });
  document.querySelectorAll("#steps .now").forEach((li) => li.classList.remove("now"));
  $("steps").append(item);
  item.scrollIntoView({ block: "nearest" });
  state.steps[event.n] = step;
}

function hear(event) {
  const step = state.steps[event.n];
  switch (event.type) {
    case "thinking":
      $("state").textContent = `The model is thinking (action ${event.n})…`;
      break;
    case "action":
      addStep(event);
      if (event.action && state.following && event.action.action !== "answer") {
        fillBar(event.action);
      }
      break;
    case "result":
      Object.assign(step, { request: event.request, result: event.result });
      step.read.textContent = event.text;
      step.read.hidden = false;
      step.item.classList.toggle("bad", Boolean(event.result.error));
      if (state.following) view(step);
      break;
    case "told":
      step.read.textContent = event.text;
      step.read.hidden = false;
      step.item.classList.add("bad");
      break;
    case "answer":
      $("answer").replaceChildren("Its answer:", el("strong", {}, event.entry
        ? entryLink(event.entry) : event.text), pagesSeen(event.pages),
      el("p", { textContent: "A model can be wrong: check the pages." }));
      $("answer").hidden = false;
      $("state").textContent = "Done";
      break;
    case "stopped":
    case "failed":
      $("state").textContent = event.type === "stopped" ? `Ended: ${event.message}`
        : `No answer: ${event.message}`;
      if (event.pages.length) {
        $("answer").replaceChildren(pagesSeen(event.pages));
        $("answer").hidden = false;
      }
      break;
    case "end":
      finish();
      break;
  }
}

function pagesSeen(pages) {
  return el("p", {}, ...(pages.length ? ["Pages it opened: ", ...listed(pages)]
    : ["It opened no page."]));
}

// ---- settings ---------------------------------------------------------------------------------
function openSettings() {
  const { endpoint, can_change: free } = state.info;
  $("url").value = endpoint.base_url;
  $("model").value = endpoint.model;
  $("key").value = "";
  $("key").placeholder = endpoint.has_key ? "stored on the server" : "";
  for (const id of ["url", "model", "key", "save"]) $(id).disabled = !free;
  $("locked").hidden = free;
  $("tested").textContent = "";
  $("settings").showModal();
}

async function save() {
  try {
    state.info.endpoint = await post("api/settings", { base_url: $("url").value.trim(),
      model: $("model").value.trim(), api_key: $("key").value });
    $("key").value = "";
    $("key").placeholder = state.info.endpoint.has_key ? "stored on the server" : "";
    $("tested").textContent = "Saved until the site is started again.";
    return true;
  } catch (error) {
    $("tested").textContent = error.message;
    return false;
  }
}

async function testConnection() {
  if (state.info.can_change && !(await save())) return;
  $("tested").textContent = "Trying…";
  try {
    $("tested").textContent = (await post("api/test", {})).message;
  } catch (error) {
    $("tested").textContent = error.message;
  }
}

// ---- start ------------------------------------------------------------------------------------
async function start() {
  state.info = await (await fetch("api/info")).json();
  document.title = state.info.title;
  $("home").textContent = state.info.title;
  $("most").value = state.info.endpoint.max_actions;
  choose(null);
  welcome();
  $("home").onclick = () => { leave(); welcome(); };
  $("search").onsubmit = (e) => {
    e.preventDefault();
    if ($("query").value.trim()) {
      byHand({ action: "search", query: $("query").value, from: $("from").value,
        to: $("to").value });
    }
  };
  $("similar").onclick = () => byHand({ action: "similar" });
  $("like").onclick = () => byHand({ action: "similar", query: $("query").value });
  $("part").onclick = () => {
    const part = $("query").value.trim();
    if (part) byHand({ action: "similar", part });
    else $("page").replaceChildren(deadEnd("Which part?",
      "Type the name of the part in the search bar, for example “hat”."));
  };
  $("read").onclick = () => byHand({ action: "read_text" });
  $("file").onchange = async () => {
    const [file] = $("file").files;
    if (!file) return;
    try {
      choose((await post("api/photo", file, true)).photo);
    } catch (error) {
      $("chosen").replaceChildren(el("p", { textContent: error.message }));
    }
    $("file").value = "";
  };
  $("clear").onclick = () => choose(null);
  $("ask").onsubmit = ask;
  $("stop").onclick = () => { if (state.run) post("api/stop", { run: state.run }).catch(() => {}); };
  $("follow").onclick = () => {
    state.following = true;
    $("follow").hidden = true;
    const last = Object.values(state.steps).filter((s) => s.result).pop();
    if (last) view(last);
  };
  $("gear").onclick = openSettings;
  $("save").onclick = save;
  $("test").onclick = testConnection;
}

start();
