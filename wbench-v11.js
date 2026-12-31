(function () {
  const board = document.getElementById('leaderboard');
  const switchers = document.querySelectorAll('[data-version-switch]');
  const revised = document.getElementById('tab-navi-v11');
  const table = document.getElementById('table-navi-v11');
  const body = table.querySelector('tbody');
  const differenceLink = document.getElementById('v11-difference-link');
  const differenceNote = document.getElementById('v11-note');
  const differenceWrap = differenceLink.parentElement;
  const dimensionColumns = [
    ['overall', 'Average'],
    ['renderer', 'Quality'],
    ['setting', 'Setting'],
    ['interaction', 'Interaction'],
    ['consistency', 'Consistency'],
    ['physical', 'Physical']
  ];
  const metricColumns = [
    'aesthetic_quality', 'imaging_quality', 'temporal_flickering', 'dynamic_degree',
    'motion_smoothness', 'hpsv3_quality', 'scene_adherence', 'subject_adherence',
    'navigation_trajectory', 'event_edit_adherence', 'subject_action_adherence',
    'perspective_switch_adherence', 'background_consistency', 'spatial_consistency',
    'gated_spatial_consistency', 'perspective_consistency', 'segment_continuity',
    'geometric_consistency', 'photometric_consistency', 'subject_consistency',
    'visual_plausibility', 'causal_fidelity'
  ];
  const metadata = {
    'SeedWorld 1.0 Preview': ['camera', 'unspecified'],
    'Longcat-World': ['action', 'open-source'],
    'ABot-World 0.5 Halo': ['action', 'open-source'],
    'MiracleVision-World': ['text', 'unspecified'],
    'Jelly-World': ['camera', 'unspecified'],
    'XGEN-Jing': ['camera', 'open-source'],
    'JoyAI-Echo-1.5 (WM)': ['action', 'open-source'],
    Enuma: ['camera', 'unreleased'],
    'HiDream-O1-World': ['camera', 'unspecified'],
    gd_world: ['camera', 'unspecified'],
    'Alaya-EVOKE-Turbo': ['camera', 'open-source'],
    'VWA-World': ['action', 'open-source'],
    'Zing-0.5': ['action', 'open-source'],
    CausalPDD: ['camera', 'open-source'],
    HelixWorld: ['camera', 'open-source'],
    'LingBot-World v2': ['camera', 'open-source'],
    'HY-World 1.5': ['camera', 'open-source'],
    'Happy Oyster': ['action', 'web'],
    'Lyra 2.0': ['camera', 'open-source']
  };
  const creators = {
    'SeedWorld 1.0 Preview': 'ByteDance Seed',
    'Longcat-World': 'Meituan LongCat · Open Source',
    'ABot-World 0.5 Halo': 'AMAP, Alibaba · Open Source',
    'MiracleVision-World': 'Meitu Inc.',
    'Jelly-World': 'YuanJing',
    'XGEN-Jing': 'XGEN Labs · Open Source',
    'JoyAI-Echo-1.5 (WM)': 'JD Future Academy · Open Source',
    Enuma: 'ByteDance · Unreleased',
    'HiDream-O1-World': 'HiDream.ai',
    gd_world: 'Anonymous',
    'Alaya-EVOKE-Turbo': 'Alaya Lab · Open Source',
    'VWA-World': 'X-Era AI',
    'Zing-0.5': 'SeedLeap.ai · Open Source',
    CausalPDD: 'NVIDIA',
    HelixWorld: 'Noiz Ai · Open Source',
    'LingBot-World v2': 'Ant Group · Open Source',
    'HY-World 1.5': 'Tencent · Open Source',
    'Happy Oyster': 'Alibaba · Web',
    'Lyra 2.0': 'NVIDIA · Open Source'
  };
  const legacyDate = document.getElementById('leaderboard-updated').dateTime;
  let models = [];
  let snapshotDate = legacyDate;
  let version = 'v11';
  const legacyHandlers = new Map();
  let differenceHideTimer;

  function setActive(group, button) {
    for (const sibling of group.querySelectorAll('button')) {
      const active = sibling === button;
      sibling.classList.toggle('active', active);
      sibling.setAttribute('aria-pressed', active ? 'true' : 'false');
    }
  }

  function setButtonLabel(button, label, count) {
    const small = button.querySelector('small');
    button.childNodes[0].nodeValue = label + ' ';
    if (small && count !== undefined) small.textContent = count;
  }

  function setV11Controls(active) {
    const full = board.querySelector('[data-split="full"]');
    const navi = board.querySelector('[data-split="navi"]');
    const qwen = board.querySelector('[data-vlm="qwen"]');
    const doubao = board.querySelector('[data-vlm="doubao"]');
    const dims = board.querySelector('[data-view="dims"]');
    const metrics = board.querySelector('[data-view="metrics"]');
    if (active) {
      setActive(navi.parentElement, navi);
      setActive(qwen.parentElement, qwen);
      setActive(dims.parentElement, dims);
      full.disabled = true;
      full.setAttribute('aria-disabled', 'true');
      qwen.disabled = false;
      doubao.disabled = true;
      doubao.setAttribute('aria-disabled', 'true');
      metrics.disabled = false;
      metrics.removeAttribute('aria-disabled');
      full.textContent = 'Full · —';
      setButtonLabel(qwen, 'Qwen3.8-27B', `(${models.length})`);
      setButtonLabel(doubao, 'Doubao-Seed-2.0-lite', '—');
      setButtonLabel(metrics, 'All Metrics', '');
      differenceNote.hidden = false;
      differenceWrap.classList.remove('is-visible');
      document.getElementById('leaderboard-intro').textContent =
        'WBench 1.1 evaluates navigation cases with one judge across five dimensions. Higher is better.';
      applyV11View();
    } else {
      full.disabled = false;
      full.removeAttribute('aria-disabled');
      doubao.disabled = false;
      doubao.removeAttribute('aria-disabled');
      metrics.disabled = false;
      metrics.removeAttribute('aria-disabled');
      full.textContent = 'Full · 289';
      setButtonLabel(qwen, 'Qwen3.8-27B');
      setButtonLabel(doubao, 'Doubao-Seed-2.0-lite');
      setButtonLabel(metrics, 'Metrics');
      differenceNote.hidden = true;
      differenceWrap.classList.remove('is-visible');
      document.getElementById('leaderboard-intro').textContent =
        'Compare scores from 0 to 100 across five dimensions. Higher is better. Select any score column to sort.';
    }
    const updated = document.getElementById('leaderboard-updated');
    updated.dateTime = active ? snapshotDate : legacyDate;
    const date = new Date(updated.dateTime).toLocaleDateString('en-US', {
      month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC'
    });
    updated.textContent = 'Updated ' + date;
  }

  function renderRows(rows) {
    body.replaceChildren(...rows.map((model) => {
      const row = document.createElement('tr');
      const [modelType, availability] = metadata[model.model] || ['camera', 'unspecified'];
      row.dataset.modelType = modelType;
      row.dataset.availability = model.availability || availability;
      row.dataset.audio = 'unconfirmed';
      row.dataset.vlmOnly = 'qwen';
      const rank = document.createElement('td');
      rank.textContent = model.rank;
      row.append(rank);
      const name = document.createElement('td');
      name.className = 'v11-model';
      const icon = document.createElement('img');
      icon.className = 'model-icon';
      icon.src = model.icon;
      icon.alt = '';
      name.append(icon);
      if (model.homepage) {
        const link = document.createElement('a');
        link.href = model.homepage;
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
        link.textContent = model.model;
        name.append(link);
      } else {
        name.append(model.model);
      }
      const typeTag = document.createElement('span');
      typeTag.className = 'model-type-tag model-type-' + modelType;
      typeTag.textContent = modelType;
      const variantLine = document.createElement('span');
      variantLine.className = 'model-tag-line';
      variantLine.append(typeTag);
      if (model.variant) {
        const tag = document.createElement('span');
        tag.className = 'model-tag';
        tag.textContent = model.variant;
        variantLine.append(tag);
      }
      name.append(document.createElement('br'), variantLine, document.createElement('br'));
      const creator = document.createElement('span');
      creator.className = 'creator';
      creator.textContent = model.creator || creators[model.model] || 'WBench evaluation';
      name.append(creator);
      if (model.updated) {
        const updated = document.createElement('time');
        updated.className = 'model-updated';
        updated.dateTime = model.updated;
        updated.textContent = 'Updated ' + model.updated.replaceAll('-', '/');
        name.append(updated);
      }
      appendModelResources(name, model.model, model.homepage);
      row.append(name);
      for (const [key] of dimensionColumns) {
        const cell = document.createElement('td');
        cell.textContent = model[key].toFixed(1);
        cell.dataset.value = model[key];
        cell.dataset.columnKind = 'dimension';
        row.append(cell);
      }
      for (const key of metricColumns) {
        const cell = document.createElement('td');
        const metric = model.metrics[key];
        cell.textContent = metric ? metric.value.toFixed(1) : '—';
        if (metric) {
          cell.dataset.value = metric.value;
          cell.title = `n=${metric.n}`;
        }
        cell.dataset.columnKind = 'metric';
        row.append(cell);
      }
      return row;
    }));
    addV11ColumnRanks();
  }

  function addV11ColumnRanks() {
    const rows = [...body.rows];
    for (let column = 2; column < table.tHead.rows[0].cells.length; column += 1) {
      const scores = rows.map((row) => Number(row.cells[column].dataset.value));
      const sorted = scores.filter(Number.isFinite).sort((a, b) => b - a);
      rows.forEach((row, index) => {
        let rank = row.cells[column].querySelector('.col-rank');
        if (!rank) {
          rank = document.createElement('span');
          rank.className = 'col-rank';
          row.cells[column].append(rank);
        }
        const position = sorted.indexOf(scores[index]) + 1;
        rank.classList.toggle('rank-medal', position <= 3);
        rank.textContent = Number.isFinite(scores[index])
          ? ({1: '🥇', 2: '🥈', 3: '🥉'}[position] || '#' + position)
          : '';
        rank.title = Number.isFinite(scores[index]) ? '#' + position : '';
      });
    }
  }

  function applyV11View() {
    if (version !== 'v11') return;
    const metrics = board.querySelector('[data-view="metrics"]').classList.contains('active');
    revised.classList.toggle('metrics-view', metrics);
    for (const row of table.rows) {
      for (let column = 0; column < row.cells.length; column += 1) {
        const fixed = column < 2;
        const kind = metrics ? 'metric' : 'dimension';
        row.cells[column].style.display = fixed || row.cells[column].dataset.columnKind === kind ? '' : 'none';
      }
    }
  }

  function applyV11Filters() {
    if (version !== 'v11') return;
    const type = board.querySelector('[data-type].active').dataset.type;
    const availability = board.querySelector('[data-availability].active').dataset.availability;
    const audio = board.querySelector('[data-audio].active').dataset.audio;
    let visible = 0;
    for (const row of body.querySelectorAll('tr')) {
      const show = (type === 'all' || row.dataset.modelType === type) &&
        (availability === 'all' || row.dataset.availability === availability) &&
        (audio === 'all' || row.dataset.audio === 'yes');
      row.style.display = show ? '' : 'none';
      if (show) visible += 1;
    }
    table.style.display = visible ? '' : 'none';
    let message = revised.querySelector('.no-results');
    if (!message) {
      message = document.createElement('p');
      message.className = 'no-results';
      revised.append(message);
    }
    message.textContent = visible ? '' : 'No models match the selected filters in WBench 1.1.';
    message.style.display = visible ? 'none' : 'block';
  }

  function updateV11Counts() {
    const rows = [...body.querySelectorAll('tr')];
    const count = (attribute, value) => rows.filter((row) => row.dataset[attribute] === value).length;
    const counts = {
      type: {all: rows.length, text: count('modelType', 'text'), camera: count('modelType', 'camera'), action: count('modelType', 'action')},
      availability: {all: rows.length, 'open-source': count('availability', 'open-source'), api: count('availability', 'api'), web: count('availability', 'web'), unreleased: count('availability', 'unreleased'), unspecified: count('availability', 'unspecified')},
      audio: {all: rows.length, yes: count('audio', 'yes')}
    };
    for (const node of board.querySelectorAll('[data-type-count]')) node.textContent = `(${counts.type[node.dataset.typeCount]})`;
    for (const node of board.querySelectorAll('[data-availability-count]')) node.textContent = `(${counts.availability[node.dataset.availabilityCount]})`;
    for (const node of board.querySelectorAll('[data-audio-count]')) node.textContent = `(${counts.audio[node.dataset.audioCount]})`;
  }

  function sortBy(key, button) {
    const descending = button.dataset.direction !== 'desc';
    button.dataset.direction = descending ? 'desc' : 'asc';
    const value = (model) => model[key] ?? model.metrics[key]?.value ?? NaN;
    const sorted = [...models].sort((a, b) => {
      const av = value(a), bv = value(b);
      if (!Number.isFinite(av) && !Number.isFinite(bv)) return 0;
      if (!Number.isFinite(av)) return 1;
      if (!Number.isFinite(bv)) return -1;
      return descending ? bv - av : av - bv;
    });
    renderRows(sorted);
    applyV11Filters();
    for (const other of table.querySelectorAll('th button')) {
      if (other !== button) delete other.dataset.direction;
    }
  }

  function show(nextVersion, scroll) {
    version = nextVersion;
    const activeV11 = version === 'v11';
    board.dataset.version = version;
    document.getElementById('v11-difference-link').hidden = !activeV11;
    setV11Controls(activeV11);
    revised.hidden = !activeV11;
    for (const switcher of switchers) {
      for (const button of switcher.querySelectorAll('button')) {
        const selected = button.dataset.version === version;
        button.classList.toggle('active', selected);
        button.setAttribute('aria-pressed', selected ? 'true' : 'false');
      }
    }
    if (activeV11) {
      for (const wrap of v10Wraps) wrap.style.display = 'none';
      updateV11Counts();
      applyV11Filters();
    } else {
      // Reapply the 1.0 split, including its judge, visible table and counts.
      board.querySelector('[data-split].active').click();
    }
    if (scroll) board.scrollIntoView({block: 'start'});
  }

  for (const button of board.querySelectorAll('.filter-group button')) {
    legacyHandlers.set(button, button.onclick);
    button.onclick = () => {
      if (version !== 'v11') {
        const handler = legacyHandlers.get(button);
        if (handler) handler.call(button);
        return;
      }
      if (button.disabled) return;
      setActive(button.parentElement, button);
      applyV11View();
      applyV11Filters();
    };
  }

  switchers.forEach((switcher) => switcher.querySelectorAll('button').forEach((button) => {
    button.addEventListener('click', () => show(button.dataset.version, true));
  }));

  differenceWrap.addEventListener('pointerenter', () => {
    clearTimeout(differenceHideTimer);
    differenceWrap.classList.add('is-visible');
  });
  differenceWrap.addEventListener('pointerleave', () => {
    clearTimeout(differenceHideTimer);
    differenceHideTimer = setTimeout(() => differenceWrap.classList.remove('is-visible'), 5000);
  });
  document.addEventListener('click', (event) => {
    if (!differenceWrap.contains(event.target)) {
      clearTimeout(differenceHideTimer);
      differenceWrap.classList.remove('is-visible');
    }
  });

  fetch('data/navi-v11.json')
    .then((response) => response.json())
    .then((data) => {
      snapshotDate = data.updated;
      models = data.models;
      renderRows(models);
      for (const button of table.querySelectorAll('th button[data-sort]')) {
        button.addEventListener('click', () => sortBy(button.dataset.sort, button));
      }
      show('v11', false);
    });
})();
