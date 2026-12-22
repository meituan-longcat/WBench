const scenes = [
  ['glowing_tree_forest', 'Forest arch'],
  ['canal_walkway', 'Canal walk'],
  ['alpine_trail', 'Alpine trail'],
  ['pine_trail', 'Pine forest']
]
let scene = 0
function switchScene(step) {
  scene = (scene + scenes.length + step) % scenes.length
  const [file, label] = scenes[scene]
  document.getElementById('scene-name').textContent = label
  document.querySelectorAll('.sequence img').forEach((img, i) => {
    img.src = 'static/returns/' + file + '-' + [0, 4, 19, 60][i] + '.jpg'
    img.alt = label + ' at ' + img.nextElementSibling.textContent.toLowerCase()
  })
}
document.getElementById('prev-scene').onclick = () => switchScene(-1)
document.getElementById('next-scene').onclick = () => switchScene(1)

const durations = { all: 'Overall', L1: '1 min', L2: '3 min', L3: '5 min', L4: '10 min', L5: '20 min', L6: '40 min', H: '60 min' }
const modelGroups = [['keys', 'Action-conditioned'], ['pose', 'Pose-conditioned'], ['--', 'Reference']]
const columns = ['Excess', 'RRE', 'RTE', 'Speed', 'Idle', 'Revisit', 'Closed', 'Geometry', 'Drift', 'Quality', 'Degradation', 'Collapse', 'Runtime', 'Latency', 'Memory']
const better = col => [0, 5, 6, 9].includes(col) ? -1 : 1
const table = document.getElementById('scores')
const tiers = document.getElementById('tiers')
const filters = document.getElementById('groups')
const metrics = document.getElementById('metrics')
const requested = new URLSearchParams(location.search).get('tier')
let tier = Object.hasOwn(durations, requested) ? requested : 'all'
let group = 'all'
let order = 0
let direction = better(order)

function render() {
  let visible = [0, 5, 6, 1, 2, 3, 4]
  if (metrics.value === 'visual') visible = [0, 7, 8, 9, 10, 11]
  if (metrics.value === 'all') visible = columns.map((_, i) => i).slice(0, tier === 'all' ? 15 : 12)
  if (!visible.includes(order)) {
    order = 0
    direction = better(order)
  }
  const score = (model, col) => model.scores[tier][col]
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
  document.getElementById('cohort').textContent = tier === 'all' ? '840 sessions · All durations' : '120 sessions · ' + durations[tier]
  document.getElementById('missing').hidden = tier !== 'L1' || metrics.value === 'summary'
  table.innerHTML = html
  if (order === 0) table.parentElement.scrollLeft = 0
}
for (const [key, name] of Object.entries(durations)) {
  const button = document.createElement('button')
  button.innerHTML = '<span>' + (key === 'all' ? 'All' : key) + '</span>' + name
  button.setAttribute('aria-pressed', tier === key)
  button.onclick = () => {
    tier = key
    setActive(tiers, button)
    history.replaceState(null, '', (key === 'all' ? location.pathname : '?tier=' + key) + '#leaderboard')
    render()
  }
  tiers.append(button)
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
  for (const [key, duration] of Object.entries(durations)) {
    const headers = columns.slice(0, models[0].scores[key].length)
    const rows = [['Model', 'Parameters', 'Group', ...headers]]
    for (const [id, label] of modelGroups) {
      const ranked = models.filter(m => m.group === id).sort((a, b) => b.scores[key][0] - a.scores[key][0])
      for (const model of ranked) {
        const scores = model.scores[key].map(value => value === null ? null : { t: 'n', v: value, z: '0.00' })
        rows.push([model.name, model.size === '--' ? null : model.size, label, ...scores])
      }
    }
    const sheet = XLSX.utils.aoa_to_sheet(rows)
    sheet['!autofilter'] = { ref: sheet['!ref'] }
    sheet['!cols'] = [24, 16, 24, ...headers.map(h => Math.max(12, h.length + 5))].map(wch => ({ wch }))
    XLSX.utils.book_append_sheet(workbook, sheet, key === 'all' ? duration : key + ' - ' + duration)
  }
  XLSX.writeFile(workbook, 'WBench-Long.xlsx', { compression: true })
}

const clips = [...document.querySelectorAll('.tiles video')]
const play = document.getElementById('play-all')
const stops = document.getElementById('stops')
let playing = false
function playAll(enabled) {
  playing = enabled
  play.textContent = enabled ? 'Pause all' : 'Play all'
  clips.forEach(video => enabled ? video.play() : video.pause())
}
play.onclick = () => playAll(!playing)
stops.onclick = event => {
  const button = event.target.closest('button')
  if (!button) return
  setActive(stops, button)
  clips.forEach((video, i) => {
    video.src = 'static/hour/' + button.dataset.minute + '_' + i + '.mp4'
  })
  playAll(true)
}
new IntersectionObserver(([entry]) => {
  if (!entry.isIntersecting && playing) playAll(false)
}).observe(document.querySelector('.tiles'))
