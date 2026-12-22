function setActive(group, selected) {
  for (const item of group.querySelectorAll('button')) {
    item.setAttribute('aria-pressed', item === selected)
  }
}

document.querySelector('#copy').onclick = async function () {
  const bib = document.querySelector('#bibtex')
  if (navigator.clipboard) {
    await navigator.clipboard.writeText(bib.textContent)
  } else {
    // Local previews over HTTP do not have access to the Clipboard API.
    const selection = window.getSelection()
    selection.selectAllChildren(bib)
    if (!document.execCommand('copy')) {
      this.textContent = 'Select and copy'
      return
    }
    selection.removeAllRanges()
  }
  this.textContent = 'Copied'
  setTimeout(() => { this.textContent = 'Copy BibTeX' }, 1600)
}
