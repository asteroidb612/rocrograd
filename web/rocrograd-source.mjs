// Source tabs for the rocrograd library: a large, read-only, highlighted view
// of the project files in the active notebook, so what is shown is what runs.
import { CellEditor } from './cell-editor.mjs';

export const sourceFiles = ['Expr.roc', 'Net.roc'];

// The notebook's own copy wins. A notebook without the file shows the library's.
export function sourceView(path, files = [], base = null) {
  const own = files.find(file => file.path === path)?.source;
  const library = base?.files.get(path)?.source;
  if (own === undefined) {
    return library === undefined ? null
      : {source: library, note: 'Library version. This notebook does not include this file.'};
  }
  if (library === undefined) return {source: own, note: 'This notebook’s copy.'};
  return {source: own, note: own === library ? 'This notebook’s copy, unchanged from the library.' : 'Edited in this notebook.'};
}

export function bindSourceViewer({ highlighter, base, active }) {
  const $ = id => document.getElementById(id);
  const dialog = $('source-dialog'), tabs = $('source-tabs'), body = $('source-body'), note = $('source-note');
  let editor = null, files = [];
  const clear = () => { editor?.destroy(); editor = null; body.replaceChildren(); };
  const show = path => {
    clear();
    for (const tab of tabs.children) {
      const selected = tab.dataset.path === path;
      tab.setAttribute('aria-selected', String(selected)); tab.tabIndex = selected ? 0 : -1;
      if (selected) body.setAttribute('aria-labelledby', tab.id);
    }
    const view = sourceView(path, files, base);
    note.textContent = view ? view.note : `${path} is not available.`;
    if (view) editor = new CellEditor(body, {source: view.source, label: `${path} source`, highlighter, readOnly: true});
  };
  const open = path => {
    // Read the files each time: the active notebook and its files can change.
    files = active().notebook.state?.files ?? [];
    dialog.showModal(); show(path);
    tabs.querySelector('[aria-selected=true]').focus();
  };
  for (const path of sourceFiles) {
    const button = document.createElement('button');
    button.type = 'button'; button.textContent = path; button.dataset.path = path;
    button.title = `Read the source of ${path}`; button.setAttribute('aria-haspopup', 'dialog');
    button.onclick = () => open(path);
    $('rocrograd-sources').append(button);
    const tab = document.createElement('button');
    tab.type = 'button'; tab.textContent = path; tab.dataset.path = path; tab.id = `source-tab-${path.replace('.', '-')}`;
    tab.setAttribute('role', 'tab'); tab.setAttribute('aria-controls', body.id);
    tab.onclick = () => show(path);
    tabs.append(tab);
  }
  tabs.addEventListener('keydown', event => {
    const all = [...tabs.children], at = all.indexOf(event.target);
    if (at < 0 || !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? all.length - 1 : (at + (event.key === 'ArrowRight' ? 1 : -1) + all.length) % all.length;
    show(all[next].dataset.path); all[next].focus();
  });
  // The close event is asynchronous; ignore it if the dialog has been reopened.
  dialog.addEventListener('close', () => { if (!dialog.open) clear(); });
}
