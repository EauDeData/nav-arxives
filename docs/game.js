/* The game of Fig. 3: you are the proposer.  All answers were played by the real navigator
   beforehand (scripts/play_mock_puzzles.py); nothing is made up here. */
(() => {
  const $ = id => document.getElementById(id), GAME = window.GAME;
  if (!GAME) return;

  // what a link is called on a button: from the page you are on to the next one
  const LINKS = {
    person: 'the person in this photo', place: 'the place in this photo', article: 'the subject of this photo',
    'founded by': 'its founder', 'founded by of': 'something founded', award: 'an award received', 'award of': 'someone who received it',
    'died in': 'place of death', 'died in of': 'someone who died there', 'born in': 'birthplace', 'born in of': 'someone born there',
    'educated at': 'place of study', 'educated at of': 'someone who studied there', employer: 'an employer', 'employer of': 'someone employed there',
    party: 'political party', 'party of': 'a member', 'position held': 'a position held', conflict: 'a war fought', 'conflict of': 'someone who fought in it',
    'member of': 'a group they belonged to', 'member of of': 'a member', 'influenced by': 'someone who influenced them', 'influenced by of': 'someone they influenced',
    'student of': 'a teacher', 'student of of': 'a student', 'child of': 'a parent', child: 'a child', 'notable work': 'a notable work',
    'creator of': 'a work', creator: 'its creator', headquarters: 'headquarters', 'headquarters of': 'an organisation based there',
    participant: 'a participant', 'participant of': 'an event they took part in', 'cast of': 'a film they acted in', cast: 'an actor',
    'succeded or preceded by': 'predecessor or successor', 'most seen with': 'the person most often in the same photos', 'most seen in': 'the place most often in the photos',
  };
  const MOVES = {
    similar: () => 'Looks for similar photos', like: w => `Similar photos, with the words “${w}”`, part: w => `Similar photos for one part: ${w}`,
    search: w => `Searches “${w}”`, open: w => `Opens ${w}`, find: w => `Looks for photos of ${w}`, compare: w => `Compares ${w}`,
    read_text: () => 'Reads the text in the photo', answer: w => `Answers ${w}`, invalid: () => 'Writes something that is not an action',
  };
  const link = step => LINKS[step] || step;
  const pay = share => 4 * share * (1 - share);
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };

  let photo = 0, path = [], asked = false, best = 0;
  const nodes = () => GAME[photo].nodes;
  const node = () => nodes()[path.join('|')];
  const starts = () => Object.keys(nodes()).filter(k => !k.includes('|'));
  const solved = n => n.tries.reduce((sum, t) => sum + t[0], 0);

  function choose(i) {
    photo = i; asked = false;
    path = starts().length === 1 ? [...starts()] : [];
    draw();
  }

  function walk() {
    const list = $('walk'); list.replaceChildren();
    path.forEach((step, i) => {
      const item = el('li'), names = nodes()[path.slice(0, i + 1).join('|')].at;
      item.append(el('span', '', link(step)), el('b', '', names.join(' · ')));
      list.append(item);
    });
    const menu = $('menu'), options = path.length ? node().next : starts(); menu.replaceChildren();
    $('menu-title').textContent = options.length ? 'Follow a link' : 'No further links';
    options.forEach(step => {
      const b = el('button', 'chip mono', link(step)); b.type = 'button';
      b.onclick = () => { path.push(step); asked = false; draw(); $('menu').querySelector('button')?.focus({ preventScroll: true }); };
      menu.append(b);
    });
    $('undo').disabled = path.length <= (starts().length === 1 ? 1 : 0);
    $('ask').disabled = !path.length || !node().tries || asked;
  }

  function attempts(n) {
    const list = $('tries'); list.replaceChildren();
    for (let i = 0; i < 8; i++) {
      const item = el('li');
      if (n) {
        const [right, answer, moves] = n.tries[i], box = el('details'), row = el('summary'), dots = el('span', 'moves'), steps = el('ol');
        box.name = 'attempt'; if (!right) item.className = 'miss';
        moves.forEach(([tool, words, on]) => {
          dots.append(el('i', tool === 'answer' ? 'end' : on ? 'on' : 'off'));
          steps.append(el('li', on ? 'on' : '', (MOVES[tool] || MOVES.invalid)(words)));
        });
        row.append(dots, el('b', '', `${answer || 'No answer'} ${right ? '✓' : '✕'}`)); box.append(row, steps); item.append(box);
      } else item.append(el('span', 'waiting mono', `Attempt ${i + 1}`));
      list.append(item);
    }
  }

  function verdict(n) {
    const count = n ? solved(n) : null, share = n ? count / 8 : 0, value = pay(share);
    $('score').textContent = n ? `${count} / 8` : '– / 8';
    const x = 10 + 280 * share, y = 96 - 80 * value;
    $('dot').setAttribute('cx', x); $('dot').setAttribute('cy', y); $('drop').setAttribute('x1', x); $('drop').setAttribute('x2', x); $('drop').setAttribute('y1', y);
    $('pay').classList.toggle('empty', !n); $('lesson').classList.toggle('empty', !n);
    if (n) best = Math.max(best, value);
    $('best').textContent = best.toFixed(2);
    $('pay-value').textContent = n ? value.toFixed(2) : '–';
    $('pay-text').textContent = !n ? 'Too easy or too hard earns nothing. Half solved earns 1.'
      : count === 0 ? 'Never solved: too hard, no pay.' : count === 8 ? 'Always solved: too easy, no pay.'
      : count === 4 ? 'Half solved: full pay. This is what the proposer looks for.' : count < 4 ? 'On the hard side.' : 'On the easy side.';
    const bars = $('bars'); bars.replaceChildren();
    if (n) n.tries.forEach(([right], i) => {
      const r = document.createElementNS('http://www.w3.org/2000/svg', 'rect'), d = right - share;
      for (const [k, v] of Object.entries({ class: d > 0 ? 'up' : 'down', x: 14 + 35 * i, width: 24, y: 55 - 48 * Math.max(d, 0), height: 48 * Math.abs(d) })) r.setAttribute(k, v);
      bars.append(r);
    });
    $('lesson-text').textContent = !n ? 'Each attempt is compared with the average of the eight.'
      : count === 0 || count === 8 ? 'All eight ended the same way, so there is almost nothing to compare: almost no lesson.'
      : 'Each attempt against the average of the eight. What the better ones did becomes more likely, what the worse ones did less.';
  }

  function draw() {
    const n = asked ? node() : null;
    $('photo').src = `mock_archive/images/${GAME[photo].file}`; $('photo').alt = GAME[photo].text;
    $('photos').querySelectorAll('button').forEach((b, i) => b.setAttribute('aria-pressed', i === photo));
    $('question').textContent = path.length && node().q ? node().q.replace('the political party the political party', 'the political party') : 'Walk a little further to get a puzzle.';
    walk(); attempts(n); verdict(n);
  }

  GAME.forEach((p, i) => {
    const b = el('button'), img = el('img'); b.type = 'button'; img.src = `mock_archive/images/${p.file}`; img.alt = p.text; img.loading = 'lazy';
    b.append(img); b.onclick = () => choose(i); $('photos').append(b);
  });
  $('undo').onclick = () => { path.pop(); asked = false; draw(); };
  $('ask').onclick = () => { asked = true; draw(); };
  $('total').textContent = GAME.reduce((sum, p) => sum + Object.values(p.nodes).filter(n => n.tries).length, 0);

  // begin with a finished example, so that the figure can be read without playing
  const first = 'person|award|founded by|spouse';
  if (nodes()[first]?.tries) { path = first.split('|'); asked = true; draw(); best = 0; $('best').textContent = '0.00'; } else choose(0);
})();
