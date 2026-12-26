"use strict";
// A film is a function of time.  build(data, folder) makes all elements and a list of effects;
// render(t) lets every effect set its element for the moment t (in seconds).  Nothing depends on
// a clock, so every picture can be made again.  Texts are set as text, never as HTML.

const $ = (id) => document.getElementById(id);
const effects = [];
const cursor = [];
const clicks = [];
let look = "";

// ---- elements ---------------------------------------------------------------------------------
function el(tag, options = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(options)) {
    if (key === "class") node.className = value;
    else if (key === "style") Object.assign(node.style, value);
    else node[key] = value;
  }
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}
const add = (parent, node) => parent.appendChild(node);
const plain = (name) => String(name ?? "").toLowerCase().normalize("NFD")
  .replace(/[\u0300-\u036f]/g, "").replace(/\s*\([\d,]+( km)?\)$/, "").trim();

// names of facts in the graph that read badly on a page
const WORDS = { "most seen in": "place seen most", "most seen with": "person seen most",
  "cast of": "acted in", cast: "actors", director: "directed by", "director of": "directed",
  writer: "written by", "writer of": "wrote", producer: "produced by", "producer of": "produced",
  "born in of": "born here", "died in of": "died here", "educated at": "studied at",
  "educated at of": "studied here", "award of": "received by", "employer of": "worked here",
  "student of of": "students", "influenced by of": "influenced", "founded by of": "founded",
  "member of of": "members", "party of": "members", conflict: "fought in",
  "conflict of": "fought here", "headquarters of": "based here", headquarters: "based in" };
function words(relation) {
  const name = relation.replace(/ \(\d+\)$/, "").trim();
  return WORDS[name] || name.replace(/ of of$/, " of");
}

// ---- effects ----------------------------------------------------------------------------------
const ease = (x) => (x < 0 ? 0 : x > 1 ? 1 : x * x * (3 - 2 * x));

function effect(change) { effects.push(change); }

function show(node, from, to = 1e9, fade = 0.3, rise = 0) {
  effect((t) => {
    const into = ease((t - from) / fade);
    const shown = Math.min(into, 1 - ease((t - to) / Math.min(fade, 0.2)));
    node.style.opacity = shown;
    if (rise) node.style.transform = `translateY(${(1 - into) * rise}px)`;
    return shown.toFixed(2);
  });
}

function mark(node, name, from, to = 1e9) {
  effect((t) => {
    const on = t >= from && t < to;
    node.classList.toggle(name, on);
    return on ? 1 : 0;
  });
}

// text that changes: [{at, text, typing}], in order of time
function telling(node, moments) {
  effect((t) => {
    const now = moments.filter((m) => m.at <= t).pop();
    let text = now ? now.text : "";
    if (now && now.typing) {
      text = text.slice(0, Math.floor(((t - now.at) / now.typing) * text.length));
    }
    if (node.textContent !== text) node.textContent = text;
    return text.length + text.slice(-6);
  });
}

function press(node, t) {
  const box = node.getBoundingClientRect();
  const x = box.left + Math.min(box.width / 2, 110);
  const y = box.top + box.height / 2;
  const last = cursor[cursor.length - 1] || { x: 960, y: 800, at: 0 };
  cursor.push({ x: last.x, y: last.y, at: Math.max(last.at, t - 0.55) }, { x, y, at: t });
  clicks.push({ x, y, at: t });
}

function moveCursor() {
  effect((t) => {
    let from = { x: 960, y: 1000, at: 0 };
    let next = null;
    for (const stop of cursor) {
      if (stop.at > t) { next = stop; break; }
      from = stop;
    }
    let { x, y } = from;
    if (next) {
      const share = ease((t - (next.at - 0.5)) / 0.5);
      x += (next.x - x) * share;
      y += (next.y - y) * share;
    }
    $("cursor").style.transform = `translate(${x - 5}px, ${y - 3}px)`;
    const click = clicks.find((c) => t >= c.at && t < c.at + 0.35);
    $("ripple").style.opacity = click ? 1 - (t - click.at) / 0.35 : 0;
    if (click) {
      $("ripple").style.transform =
        `translate(${click.x - 30}px, ${click.y - 30}px) scale(${0.4 + (t - click.at) * 2.4})`;
    }
    return x.toFixed(1) + y.toFixed(1) + (click ? t.toFixed(3) : "");
  });
}

// ---- the proposer -----------------------------------------------------------------------------
function badge(kind, name, about) {
  return el("div", { class: "badge" }, el("div", { class: `bot ${kind}-bot` }),
    el("div", {}, name, el("small", { textContent: about })));
}

function makerScene(d, start) {
  const scene = $("maker");
  const record = d.record.replace(/ \| /g, " · ");
  scene.append(
    el("div", { class: "at", style: { left: "60px", top: "40px" } },
      badge("maker", "Puzzle maker", "sees the photo and its record")),
    el("img", { class: "photo at", src: d.photo,
      style: { left: "60px", top: "135px", width: "520px", height: "520px" } }),
    el("div", { class: "at", style: { left: "60px", top: "680px", width: "520px" } },
      el("p", { class: "label", textContent: "Record" }),
      el("p", { style: { fontSize: "19px", marginTop: "8px" },
        textContent: record.slice(0, 300) + (record.length > 300 ? "…" : "") })),
    el("p", { class: "label at", style: { left: "660px", top: "50px" },
      textContent: "Its walk through the graph" }),
    el("p", { class: "made-by", textContent: d.made_by }));
  const steps = add(scene, el("p", { class: "label at", style: { left: "666px", top: "655px" },
    textContent: "Steps it can take" }));
  const bar = add(scene, el("div", { class: "question bar" }));

  let now = start + 0.9;
  let menu = drawMenu(d.first);
  let shownFrom = start;
  const nodes = [];
  const gone = [];
  const said = [{ at: 0, text: "The puzzle appears here." }];

  function drawMenu(options) {
    const none = options.length && options[0].startsWith("none");
    const names = none ? ["nowhere left to go"] : options.slice(0, 26);
    return add(scene, el("div", { class: "menu" }, ...names.map((name) => {
      const chip = el("span", { class: "chip", textContent: words(name) });
      chip.step = plain(name);
      return chip;
    })));
  }
  function trouble(text) {
    show(add(scene, el("p", { class: "trouble", textContent: text })), now, now + 1);
    now += 1;
  }

  for (const turn of d.walk) {
    const action = turn.action || {};
    if (action.action === "finish" && !turn.error) break;
    if (action.action === "take") {
      const wanted = plain(action.step);
      const chip = [...menu.children].find((c) => c.step === wanted) ||
        [...menu.children].find((c) => c.step.startsWith(wanted));
      if (chip && chip.offsetTop + chip.offsetHeight <= 178) {
        press(chip, now + 0.55);
        mark(chip, "taken", now + 0.5);
      }
      now += 0.75;
      if (turn.error) {
        trouble(/is the most/.test(turn.error) ? "No more steps are allowed this time"
          : "Not possible from here");
        continue;
      }
      nodes.push(drawNode(turn, nodes.length));
    } else if (action.action === "undo") {
      now += 0.6;
      const last = nodes.pop();
      if (last) gone.push({ ...last, until: now });
    } else {
      trouble(action.action === "finish" ? "It cannot finish here" : "Not a usable action");
      continue;
    }
    said.push({ at: now + 0.1, text: turn.question || said[0].text });
    show(menu, shownFrom, now);
    menu = drawMenu(turn.menu);
    shownFrom = now + 0.15;
    now += 1.05;
  }
  function drawNode(turn, i) {
    const left = 660 + (i % 4) * 310;
    const top = 90 + Math.floor(i / 4) * 283;
    const [name = "", ...others] = turn.at;
    const picture = d.nodes[name];
    const node = add(scene, el("div", { class: "node", style: { left: `${left}px`,
      top: `${top}px` } }, picture ? el("img", { src: picture })
      : el("div", { class: "blank", textContent: name.slice(0, 1) }),
    el("b", { textContent: name }),
    el("i", { textContent: others.length ? `or ${others.join(", ")}` : "" })));
    const edge = i ? add(scene, el("div", { class: "edge", style: { left: `${left - 70}px`,
      top: `${top - 13}px` }, textContent: `${words(turn.path[turn.path.length - 1])} →` }))
      : null;
    return { node, edge, from: now };
  }
  if (d.idle) trouble(d.idle);
  said.push({ at: now, text: d.question });
  show(menu, shownFrom, now);
  for (const { node, edge, from, until } of [...nodes, ...gone]) {
    show(node, from, until, 0.35, 24);
    if (edge) show(edge, from + 0.15, until);
  }
  telling(bar, said);
  if (nodes.length) mark(nodes[nodes.length - 1].node, "goal", now + 0.1);
  show(steps, -1, now);
  show(add(scene, el("p", { class: "done", textContent:
    "Puzzle finished. Only the photo and the question go to the other model." })), now + 0.3);
  now += 2.6;
  show(scene, start - 0.1, now);
  return now;
}

// ---- the navigator ----------------------------------------------------------------------------
function solverScene(d, start) {
  const scene = $("solver");
  const goals = d.truth.map(plain);
  const way = d.route.map(plain);
  const kind = (name) => (goals.includes(plain(name)) ? "goal"
    : way.includes(plain(name)) ? "way" : "");
  const link = (name) => {
    const node = el("a", { class: kind(name), textContent: name });
    node.entry = plain(name);
    return node;
  };
  const listed = (names) => names.flatMap((n, i) => (i ? [", ", link(n)] : [link(n)]));

  const mini = el("img", { src: d.photo });
  const typed = el("span");
  const searchButton = el("div", { class: "button", textContent: "Search" });
  const similarButton = el("div", { class: "button", textContent: "Similar photos" });
  const readButton = el("div", { class: "button green", textContent: "Read text" });
  const answer = el("div", { class: "answer" });
  const dots = Array.from({ length: 8 }, () => el("i"));
  const caption = el("div", { class: "caption" });
  const home = el("div", { class: "screen" }, el("p", { class: "welcome" },
    el("b", { textContent: "The Archive" }), `${d.photos.toLocaleString("en")} photos and ` +
    `${d.entries.toLocaleString("en")} pages of people, places and more`));
  const view = el("div", { class: "window" }, el("div", { class: "tools" },
    el("div", { class: "logo", textContent: "The Archive" }),
    el("div", { class: "search" }, mini, typed, searchButton), similarButton, readButton),
  home, caption);
  scene.append(el("div", { class: "side" },
    badge("solver", "Navigator", "sees only the photo and the question"),
    el("img", { class: "photo", src: d.photo }),
    el("div", { class: "question", textContent: d.question }),
    el("div", { class: "dots" }, ...dots), answer,
    el("p", { class: "legend", textContent: "Orange: on the way of the puzzle. Green: the " +
      "answer. The colours are for you: the model does not see them." })), view,
  el("p", { class: "made-by", textContent: d.made_by }));

  const bar = [{ at: 0, text: "" }];
  const captions = [{ at: 0, text: "" }];
  const photoShown = [];
  let now = start + 1.5;
  let screen = home;
  show(home, start - 1, 1e9, 0.1);
  mini.style.display = "none";

  function write(text, withPhoto) {
    press(typed, now + 0.5);
    const typing = Math.min(1.2, text.length / 26);
    bar.push({ at: now + 0.6, text, typing });
    if (withPhoto) photoShown.push(now + 0.5);
    now += 0.6 + typing;
    press(searchButton, now + 0.4);
    now += 0.5;
  }
  function visibleLink(name) {
    const frame = screen.getBoundingClientRect();
    return [...screen.querySelectorAll("a, b")].find((a) => a.entry === plain(name) &&
      a.getBoundingClientRect().bottom < frame.bottom - 10);
  }
  const labels = {
    similar: () => "Looks for photos like this one",
    part: (a) => `Looks at one part of the photo: ${a.name}`,
    like: (a) => `Looks for photos like this one + “${a.query}”`,
    search: (a) => `Searches “${a.query}”`,
    open: (a) => `Opens the page: ${a.entry}`,
    find: (a) => `Looks for both together: ${a.entry} + ${a.other}`,
    compare: (a) => `Compares: ${[].concat(a.entries).join(", ")}`,
    read_text: () => "Reads the text in the photo",
  };
  function perform(a) {
    if (a.action === "similar" || a.action === "read_text") {
      press(a.action === "similar" ? similarButton : readButton, now + 0.55);
      photoShown.push(now + 0.55);
      bar.push({ at: now + 0.55, text: "" });
      now += 0.95;
    } else if (a.action === "open" && visibleLink(a.entry)) {
      const target = visibleLink(a.entry);
      press(target, now + 0.6);
      mark(target, "pressed", now + 0.45);
      now += 0.75;
      bar.push({ at: now, text: a.entry });
    } else if (a.action) {
      const years = a.from || a.to ? `  ${a.from || ""}–${a.to || ""}` : "";
      write({ part: a.name, like: a.query, open: a.entry, search: `${a.query}${years}`,
        find: `${a.entry} + ${a.other}`,
        compare: [].concat(a.entries || []).join(", ") }[a.action] || "",
      ["part", "like", "compare"].includes(a.action));
    } else now += 0.4;
  }

  const card = (p) => {
    const who = [...p.who].sort((x, y) => goals.includes(plain(y)) - goals.includes(plain(x)));
    const name = el("b", { textContent: who.slice(0, 2).join(", ") || "no names",
      class: who.length ? kind(who[0]) : "" });
    name.entry = plain(who[0]);
    return el("div", { class: `card ${who.some((n) => goals.includes(plain(n))) ? "goal" : ""}` },
      el("img", { src: p.src }), name,
      el("p", { textContent: [p.when, p.text].filter(Boolean).join(" · ") }));
  };
  function draw(step) {
    const r = step.result;
    if (step.note) {
      return [el("div", { class: "dead-end" }, step.note,
        el("p", { textContent: step.say.slice(0, 160) }))];
    }
    if (r.error) {
      const [text, names] = r.error.split(/Similar names: /);
      return [el("div", { class: "dead-end" }, text, names
        ? el("p", {}, "Did you mean ", ...listed(names.split(", "))) : null)];
    }
    if (r.facts) return drawEntry(r);
    const fit = Object.entries(r.fit || {}).filter(([, names]) => names.length);
    const title = { search: "Search results", find: "Together in the archive",
      compare: "Side by side", read_text: "Text in the photo" }[step.action.action]
      || "Photos that look like yours";
    return [el("h1", { textContent: title }), el("div", { class: "columns" },
      el("div", {}, r.say ? el("p", { class: "say", textContent: r.say.slice(0, 700) }) : null,
        el("div", { class: "grid" }, ...r.photos.slice(0, 8).map(card))),
      fit.length ? el("div", { class: "fit" }, el("h3", { textContent: "What fits best" }),
        ...fit.flatMap(([group, names]) => [el("h4", { textContent: group }),
          ...names.slice(0, 5).map(link)])) : null)];
  }
  function drawEntry(r) {
    const wanted = (name) => Boolean(kind(name));
    const seen = Object.entries({ with: "seen with", places: "seen in", themes: "themes",
      years: "years" }).filter(([key]) => r.seen[key]).map(([key, label]) => [label, r.seen[key]]);
    const facts = Object.entries(r.facts)
      .sort((x, y) => y[1].some(wanted) - x[1].some(wanted)).map(([k, v]) => [words(k), v]);
    const rows = [...facts.slice(0, 14 - seen.length), ...seen];
    return [el("h1", { class: kind(r.entry) }, r.entry, el("small", {
      textContent: `${r.n_photos} photo${r.n_photos === 1 ? "" : "s"}` })),
    el("div", { class: "columns" }, el("div", {}, ...rows.map(([name, names]) =>
      el("div", { class: "fact" }, el("span", { textContent: name }), el("div", {},
        ...listed([...names].sort((x, y) => wanted(y) - wanted(x)).slice(0, 5)))))),
    r.photos.length ? el("div", { class: "grid pair" }, ...r.photos.slice(0, 4).map(card))
      : null)];
  }

  const written = [{ at: 0, text: "Answer…" }];
  d.steps.forEach((step, i) => {
    const action = step.action || {};
    if (dots[i]) mark(dots[i], "used", now);
    if (action.action === "answer") {
      captions.push({ at: now, text: "Answers" });
      press(answer, now + 0.6);
      const text = String(action.entry || "");
      const typing = Math.min(1.3, text.length / 22) || 0.1;
      written.push({ at: now + 0.7, text, typing });
      mark(answer, d.right ? "right" : "wrong", now + 1.2 + typing);
      now += 2.2 + typing;
      return;
    }
    const label = labels[action.action];
    captions.push({ at: now, text: label ? label(action) : "Writes something unusable" });
    perform(action);
    screen = view.insertBefore(el("div", { class: "screen" }, ...draw(step)), caption);
    show(screen, now, 1e9, 0.22);
    now += step.note || step.result.error ? 1.35 : 1.95;
    captions.push({ at: now - 0.05, text: "" });
  });
  telling(typed, bar);
  telling(answer, written);
  telling(caption, captions);
  effect((t) => {
    const on = captions.filter((c) => c.at <= t).pop().text ? 1 : 0;
    caption.style.opacity = on;
    return on;
  });
  effect((t) => {
    const last = bar.filter((b) => b.at <= t).pop();
    const on = photoShown.some((at) => at <= t && Math.abs(at - last.at) < 0.2);
    mini.style.display = on ? "block" : "none";
    return on ? 1 : 0;
  });
  show(scene, start - 0.1);
  return now;
}

// ---- the whole film ---------------------------------------------------------------------------
function build(d, folder) {
  const base = el("base", { href: folder }); // photos lie beside the data
  document.head.append(base);
  $("title").append(el("div", { class: "bots" }, el("div", { class: "bot maker-bot" }),
    el("div", { class: "bot solver-bot" })), el("h1", { textContent: d.title }),
  el("p", { textContent: "One model makes a puzzle by walking through an archive. " +
    "The other has to solve it." }), el("p", { textContent: d.made_by }));
  show($("title"), -1, 2.6);
  let now = makerScene(d, 2.6);
  now = solverScene(d, now);
  $("end").append(
    el("div", { class: "mark", textContent: d.right ? "✓" : "✗",
      style: { background: d.right ? "#2e8b57" : "#b23a48" } }),
    el("h1", { textContent: d.answer || "no answer" }),
    ...(d.right ? [] : [el("p", { textContent: `The puzzle wanted: ${d.truth.join(" or ")}` })]),
    el("div", { class: "route" }, ...d.route.flatMap((name, i) =>
      [...(i ? [el("b", { textContent: "→" })] : []), el("span", { textContent: name })])),
    el("p", { textContent: `Solved in ${d.solved} of ${d.attempts} attempts` }),
    ...(d.note ? [el("p", { textContent: d.note })] : []),
    el("p", { textContent: d.made_by }));
  show($("end"), now, 1e9, 0.35);
  moveCursor();
  render(0);
  return now + (d.note ? 6 : 3.6);
}

function render(t) {
  look = effects.map((change) => change(t)).join(",");
  return look;
}
