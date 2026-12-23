function loopInView(container, button, label) {
  const videos = container.querySelectorAll('video')
  let enabled = !matchMedia('(prefers-reduced-motion: reduce)').matches
  let visible = false
  function update() {
    const action = enabled ? 'Pause' : 'Play'
    button.setAttribute('aria-label', action + ' ' + label)
    button.classList.toggle('paused', !enabled)
    if (videos.length > 1) button.textContent = action + ' All'
    for (const video of videos) {
      if (visible && enabled) video.play()
      else video.pause()
    }
  }
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting
    update()
  }).observe(container)
  button.onclick = () => {
    enabled = !enabled
    update()
  }
  return update
}

const scenes = [
  ['glowing_tree_forest', 'Forest Arch', 'Alaya-EVOKE', 'Walk Forward', 'the arch over the trail', false],
  ['museum_gallery', 'Museum Gallery', 'WorldCrafter', 'Look Around', 'the two marble statues', true],
  ['canal_walkway', 'Canal Walk', 'WorldPlay2', 'Turn Right', 'the gondolas along the canal', false],
  ['alpine_trail', 'Alpine Trail', 'Lyra 2.0', 'Turn Right', 'the stack of stones on the left', false],
  ['pine_trail', 'Pine Forest', 'WorldPlay2', 'Follow the Trail', 'the wooden post on the right', false]
]
const trip = document.getElementById('play-trip')
const updateTrip = loopInView(trip, trip, 'departure video')
let scene = 0
function switchScene(step) {
  scene = (scene + scenes.length + step) % scenes.length
  const [file, label, model, movement, landmark, matched] = scenes[scene]
  const src = 'static/returns/' + file
  document.getElementById('scene-name').textContent = label
  document.getElementById('scene-model').textContent = model
  document.getElementById('scene-count').textContent = (scene + 1) + ' of ' + scenes.length
  document.getElementById('landmark').textContent = 'Look for ' + landmark + ' at 1 and 60 minutes.'
  document.getElementById('movement').textContent = movement
  const result = document.getElementById('result')
  result.textContent = matched ? 'Match' : 'No Match'
  result.className = matched ? 'match' : 'miss'
  for (const [id, minute] of [['start-view', 0], ['first-return', 1], ['last-return', 60]]) {
    const img = document.getElementById(id)
    img.src = src + '-' + minute + '.jpg'
    img.alt = label + (minute ? ' at minute ' + minute : ' at the start')
  }
  trip.querySelector('video').src = src + '.mp4'
  updateTrip()
}
switchScene(0)
document.getElementById('prev-scene').onclick = () => switchScene(-1)
document.getElementById('next-scene').onclick = () => switchScene(1)

const durations = { all: 'Overall', L1: '1 min', L2: '3 min', L3: '5 min', L4: '10 min', L5: '20 min', L6: '40 min', H: '60 min' }
const modelGroups = [['keys', 'Action-conditioned'], ['pose', 'Pose-conditioned'], ['--', 'Reference']]
const columns = ['Excess', 'RRE', 'RTE', 'Speed', 'Idle', 'Revisit', 'Closed', 'Geometry', 'Drift', 'Quality', 'Degradation', 'Collapse', 'Runtime', 'Latency', 'Memory']
const better = col => [0, 5, 6, 9].includes(col) ? -1 : 1
const table = document.getElementById('scores')
const split = document.getElementById('split')
const duration = document.getElementById('duration')
const filters = document.getElementById('groups')
const metrics = document.getElementById('metrics')
for (const [key, name] of Object.entries(durations)) {
  duration.add(new Option(key === 'all' ? name : key + ' · ' + name, key))
}
const params = new URLSearchParams(location.search)
if (params.get('split') === 'dev') split.value = 'dev'
if (Object.hasOwn(durations, params.get('tier'))) duration.value = params.get('tier')
let group = 'all'
let order = 0
let direction = better(order)

function render() {
  const tier = duration.value
  let visible = [0, 5, 6, 1, 2, 3, 4]
  if (metrics.value === 'visual') visible = [0, 7, 8, 9, 10, 11]
  if (metrics.value === 'all') visible = columns.map((_, i) => i).slice(0, tier === 'all' ? 15 : 12)
  if (!visible.includes(order)) {
    order = 0
    direction = better(order)
  }
  const score = (model, col) => model.scores[split.value][tier][col]
  const compare = (a, b) => {
    const left = score(a, order)
    const right = score(b, order)
    if (left === null || right === null) return (left === null) - (right === null)
    return direction * (left - right)
  }
  const header = visible.map(col => {
    const sorted = order === col ? 'aria-sort="' + (direction > 0 ? 'ascending' : 'descending') + '"' : ''
    const arrow = better(col) < 0 ? '↑' : '↓'
    return `<th scope="col" ${sorted}><button data-col="${col}">${columns[col]} <span>${arrow}</span></button></th>`
  }).join('')
  let html = '<thead><tr><th scope="col">Model</th>' + header + '</tr></thead>'
  for (const [key, label] of modelGroups) {
    if (key !== '--' && group !== 'all' && key !== group) continue
    const rows = models.filter(m => m.group === key).sort(compare)
    const ranks = visible.map(col => {
      if (key === '--') return []
      const values = new Set(rows.map(m => score(m, col)).filter(n => n !== null))
      return [...values].sort((a, b) => better(col) * (a - b))
    })
    html += `<tbody><tr class="group"><th colspan="${visible.length + 1}" scope="rowgroup"><span>${label}</span></th></tr>`
    for (const model of rows) {
      const cells = visible.map((col, i) => {
        const value = score(model, col)
        const rank = ranks[i].indexOf(value)
        const mark = rank === 0 ? 'best' : rank === 1 ? 'second' : ''
        return `<td class="${mark} ${col === order ? 'selected' : ''}">${value === null ? '—' : value.toFixed(2)}</td>`
      }).join('')
      const size = model.size === '--' ? '' : model.size
      html += `<tr><th scope="row"><img alt="" src="static/icons/${model.icon}.png">${model.name} <small>${size}</small></th>${cells}</tr>`
    }
    html += '</tbody>'
  }
  const perTier = split.value === 'dev' ? 24 : 120
  document.getElementById('cohort').textContent = tier === 'all'
    ? perTier * 7 + ' sessions · All durations'
    : perTier + ' sessions · ' + durations[tier]
  const incomplete = tier === 'L1' || (tier === 'all' && split.value === 'dev')
  document.getElementById('missing').hidden = !incomplete || metrics.value === 'summary'
  table.innerHTML = html
  if (order === 0) table.parentElement.scrollLeft = 0
}
split.onchange = duration.onchange = () => {
  if (split.value === 'dev') params.set('split', 'dev')
  else params.delete('split')
  if (duration.value === 'all') params.delete('tier')
  else params.set('tier', duration.value)
  history.replaceState(null, '', location.pathname + (params.size ? '?' + params : '') + '#leaderboard')
  render()
}
filters.onclick = event => {
  const button = event.target.closest('button')
  if (!button) return
  group = button.dataset.group
  setActive(filters, button)
  render()
}
metrics.onchange = render
table.onclick = event => {
  const button = event.target.closest('button')
  if (!button) return
  const col = Number(button.dataset.col)
  direction = col === order ? -direction : better(col)
  order = col
  render()
  table.querySelector('[data-col="' + col + '"]').focus({preventScroll:true})
}
render()

document.getElementById('export').onclick = () => {
  const workbook = XLSX.utils.book_new()
  for (const [key, name] of Object.entries(durations)) {
    const values = model => model.scores[split.value][key]
    const headers = columns.slice(0, values(models[0]).length)
    const rows = [['Model', 'Parameters', 'Group', ...headers]]
    for (const [id, label] of modelGroups) {
      const ranked = models.filter(m => m.group === id).sort((a, b) => values(b)[0] - values(a)[0])
      for (const model of ranked) {
        const scores = values(model).map(value => value === null ? null : { t: 'n', v: value, z: '0.00' })
        rows.push([model.name, model.size === '--' ? null : model.size, label, ...scores])
      }
    }
    const sheet = XLSX.utils.aoa_to_sheet(rows)
    sheet['!autofilter'] = { ref: sheet['!ref'] }
    sheet['!cols'] = [24, 16, 24, ...headers.map(h => Math.max(12, h.length + 5))].map(wch => ({ wch }))
    XLSX.utils.book_append_sheet(workbook, sheet, key === 'all' ? name : key + ' - ' + name)
  }
  XLSX.writeFile(workbook, 'WBench-Long-' + split.selectedOptions[0].text + '.xlsx', { compression: true })
}

const harbor = document.querySelector('.tiles')
const updateHarbor = loopInView(harbor, document.getElementById('play-all'), 'all videos')
const stops = document.getElementById('stops')
stops.onclick = event => {
  const button = event.target.closest('button')
  if (!button) return
  setActive(stops, button)
  harbor.querySelectorAll('video').forEach((video, i) => {
    video.src = 'static/hour/' + button.dataset.minute + '_' + i + '.mp4'
  })
  updateHarbor()
}
