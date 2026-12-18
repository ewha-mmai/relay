'use strict';
const tabs = [...document.querySelectorAll('.model-tabs [role="tab"]')];
const panel = document.querySelector('#result-panel');
const status = document.querySelector('#table-status');
const head = document.querySelector('#results-head');
const body = document.querySelector('#results-body');
const datasets = new Map();
let currentModel = '7b';
let requestId = 0;
const labels = {retention_pct:'R (%)',method:'Method',stage:'Stage',tflops:'TFLOPs ↓',avut:'AVUT ↑',worldsense:'WorldSense ↑',lvomnibench:'LVOmniBench ↑',omnivideobench:'OmniVideoBench ↑',average_pct:'Avg. (%) ↑'};
function cell(tag, value) { const el = document.createElement(tag); el.textContent = value; return el; }
function render(data) {
  head.replaceChildren(); body.replaceChildren();
  const columns = ['retention_pct','method','stage','tflops',...data.accuracy_columns];
  const table = head.closest('table');
  table.querySelector('colgroup')?.remove();
  const colgroup = document.createElement('colgroup');
  columns.forEach(key => {
    const col = document.createElement('col');
    col.style.width = `${100 / columns.length}%`;
    colgroup.append(col);
  });
  table.prepend(colgroup);
  const headings = document.createElement('tr');
  columns.forEach(key => { const th=cell('th',labels[key]); th.scope='col'; headings.append(th); });
  head.append(headings);
  let previous;
  const rows = data.rows;
  rows.forEach(row => {
    const tr = document.createElement('tr');
    if(row.highlight) tr.classList.add('ours');
    if(row.retention_pct === 100) tr.classList.add('full');
    if(previous !== undefined && previous !== row.retention_pct) tr.classList.add('group-start');
    previous = row.retention_pct;
    columns.forEach(key => {
      const value = row[key] == null ? '—' : key === 'retention_pct' ? `${row[key]}%` : row[key];
      const td=cell('td',value);
      if((row.bold_columns || []).includes(key)) { const strong=cell('strong',value); td.replaceChildren(strong); }
      if(key === 'method' && row.publication) {
        const label = cell('span', '');
        label.className = 'method-publication';
        label.append(...Array.from(td.childNodes), cell('small', row.publication));
        td.append(label);
      }
      tr.append(td);
    });
    body.append(tr);
  });
  document.querySelector('#table-title').textContent=data.model;
  document.querySelector('#table-caption').textContent=`Performance comparison on ${data.model}`;
  const tableNumbers = {'7b':'Table 2', '30b':'Table B.1', '9b':'Table B.2'};
  document.querySelector('#table-note').textContent=`${tableNumbers[currentModel]} · ${data.model}. Reported manuscript results at 25%, 15%, and 10% retention.`;
  status.textContent='';
}
const tabList = document.querySelector('.model-tabs');
const tabIndicator = document.querySelector('.model-tab-indicator');
function moveTabIndicator() {
  const selected = tabs.find(tab => tab.getAttribute('aria-selected') === 'true');
  if (!selected || !tabIndicator) return;
  tabIndicator.style.width = `${selected.offsetWidth}px`;
  tabIndicator.style.height = `${selected.offsetHeight}px`;
  tabIndicator.style.transform = `translateX(${selected.offsetLeft}px)`;
  tabIndicator.style.top = `${selected.offsetTop}px`;
}
if ('ResizeObserver' in window) new ResizeObserver(moveTabIndicator).observe(tabList);
if (document.fonts) document.fonts.ready.then(moveTabIndicator);
let resultAnimation;
async function selectModel(model, focus=false) {
  const direction = tabs.findIndex(tab => tab.dataset.model === model) >= tabs.findIndex(tab => tab.dataset.model === currentModel) ? 1 : -1;
  const id=++requestId; currentModel=model;
  tabs.forEach(tab => { const selected=tab.dataset.model===model; tab.setAttribute('aria-selected',String(selected)); tab.tabIndex=selected?0:-1; if(selected&&focus)tab.focus(); });
  moveTabIndicator();
  panel.setAttribute('aria-labelledby',`tab-${model}`);
  panel.setAttribute('aria-busy','true');
  status.textContent='Loading results…';
  try {
    if(!datasets.has(model)) {
      const response=await fetch(`static/data/results_${model}.json`);
      if(!response.ok) throw new Error('Unable to load results');
      datasets.set(model,await response.json());
    }
    if(id===requestId) {
      render(datasets.get(model));
      panel.setAttribute('aria-busy','false');
      if (resultAnimation) resultAnimation.cancel();
      if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches && panel.animate) {
        resultAnimation = panel.animate([
          {opacity:0,transform:`translateX(${direction * 14}px)`},
          {opacity:1,transform:'translateX(0)'}
        ], {duration:300,easing:'ease-out'});
      }
    }
  } catch(error) { if(id===requestId) { panel.setAttribute('aria-busy','false'); status.textContent='Results could not be loaded. Please refresh the page or serve this folder over HTTP.'; } }
}
tabs.forEach((tab,index) => {
  tab.addEventListener('click',()=>selectModel(tab.dataset.model));
  tab.addEventListener('keydown',event=>{
    let target;
    if(event.key==='ArrowRight')target=(index+1)%tabs.length;
    if(event.key==='ArrowLeft')target=(index+tabs.length-1)%tabs.length;
    if(event.key==='Home')target=0;
    if(event.key==='End')target=tabs.length-1;
    if(target!==undefined){event.preventDefault();selectModel(tabs[target].dataset.model,true);}
  });
});
if('IntersectionObserver' in window) {
  const observer=new IntersectionObserver(entries=>entries.forEach(entry=>{
    if(entry.isIntersecting)document.querySelectorAll('.nav-links a').forEach(link=>link.classList.toggle('active',link.hash===`#${entry.target.id}`));
  }),{rootMargin:'-15% 0px -55% 0px'});
  document.querySelectorAll('main section[id]').forEach(section=>observer.observe(section));
}
selectModel('7b');

// The original figure stays readable while the focus follows each execution stage.
const framework = document.querySelector('.framework-animation');
if (framework) {
  const description = framework.querySelector('.framework-description');
  const descriptions = [
    'Most audio tokens are retained before the LLM.',
    'Video candidates are carried by summary tokens and restored at l₁.',
    'The audio-video budget is reallocated at l₂ and l₃.',
    'Audio and video tokens are removed at l₄.'
  ];
  const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
  let stage = 0;
  let playing = !motion.matches;
  let visible = true;
  let timer;
  function showStage(next) {
    stage = next;
    framework.dataset.stage = String(stage);
    description.textContent = descriptions[stage];
  }
  function updatePlayback() {
    clearInterval(timer);
    framework.classList.toggle('is-paused', !playing || !visible || document.hidden);
    if (playing && visible && !document.hidden) timer = setInterval(() => showStage((stage + 1) % 4), 3500);
  }
  document.addEventListener('visibilitychange', updatePlayback);
  motion.addEventListener('change', event => { if(event.matches) playing = false; updatePlayback(); });
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(entries => {
      visible = entries[0].isIntersecting;
      updatePlayback();
    }).observe(framework);
  }
  updatePlayback();
}

// Persist the chosen theme; use the system preference on the first visit.
const themeToggle = document.querySelector('.theme-toggle');
if (themeToggle) {
  const themePreference = window.matchMedia('(prefers-color-scheme: dark)');
  let savedTheme = null;
  try { savedTheme = localStorage.getItem('relay-theme'); } catch (_) {}
  function applyTheme(dark) {
    document.body.classList.toggle('dark-mode', dark);
    themeToggle.textContent = dark ? '☀' : '☾';
    themeToggle.setAttribute('aria-pressed', String(dark));
    themeToggle.setAttribute('aria-label', dark ? 'Switch to light mode' : 'Switch to dark mode');
  }
  applyTheme(savedTheme ? savedTheme === 'dark' : themePreference.matches);
  themeToggle.addEventListener('click', () => {
    const dark = !document.body.classList.contains('dark-mode');
    savedTheme = dark ? 'dark' : 'light';
    applyTheme(dark);
    try { localStorage.setItem('relay-theme', savedTheme); } catch (_) {}
  });
  themePreference.addEventListener('change', event => { if (!savedTheme) applyTheme(event.matches); });
}

const observationTabs = [...document.querySelectorAll('.observation-tabs [role="tab"]')];
function selectObservation(index, focus = false) {
  observationTabs.forEach((tab, i) => {
    tab.setAttribute('aria-selected', String(i === index));
    tab.tabIndex = i === index ? 0 : -1;
    document.getElementById(tab.getAttribute('aria-controls')).hidden = i !== index;
  });
  if (focus) observationTabs[index].focus();
}
observationTabs.forEach((tab, index) => {
  tab.addEventListener('click', () => selectObservation(index));
  tab.addEventListener('keydown', event => {
    let next = index;
    if (event.key === 'ArrowRight') next = (index + 1) % observationTabs.length;
    else if (event.key === 'ArrowLeft') next = (index + observationTabs.length - 1) % observationTabs.length;
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = observationTabs.length - 1;
    else return;
    event.preventDefault();
    selectObservation(next, true);
  });
});

const methodStageButtons = [...document.querySelectorAll('[data-method-stage]')];
methodStageButtons.forEach(button => button.addEventListener('click', () => {
  const selected = button.dataset.methodStage;
  methodStageButtons.forEach(item => item.setAttribute('aria-pressed', String(item.dataset.methodStage === selected)));
  document.querySelectorAll('.method-detail').forEach((detail, index) => { detail.hidden = String(index) !== selected; });
}));

// Center the method section when entering it from the main navigation.
const methodNavLink = document.querySelector('header a[href="#method"]');
if (methodNavLink) {
  methodNavLink.addEventListener('click', event => {
    const section = document.getElementById('method');
    if (!section) return;
    event.preventDefault();
    const headerHeight = document.querySelector('header').getBoundingClientRect().height;
    const rect = section.getBoundingClientRect();
    const style = getComputedStyle(section);
    const contentTop = window.scrollY + rect.top + parseFloat(style.paddingTop);
    const contentHeight = rect.height - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom);
    const availableHeight = window.innerHeight - headerHeight;
    const topGap = Math.max(24, (availableHeight - contentHeight) / 2);
    window.scrollTo({ top: Math.max(0, contentTop - headerHeight - topGap), behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' });
    if (window.location.hash !== '#method') history.pushState(null, '', '#method');
  });
}


// Align Results to its visible heading below the sticky navigation.
function alignResults(smooth = true) {
  const heading = document.querySelector('#results .eyebrow');
  if (!heading) return;
  const headerHeight = document.querySelector('header')?.getBoundingClientRect().height || 0;
  const top = window.scrollY + heading.getBoundingClientRect().top - headerHeight - 24;
  window.scrollTo({ top: Math.max(0, top), behavior: smooth && !window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'smooth' : 'instant' });
}
document.querySelectorAll('a[href="#results"]').forEach(link => {
  link.addEventListener('click', event => {
    event.preventDefault();
    if (location.hash !== '#results') history.pushState(null, '', '#results');
    alignResults();
  });
});
window.addEventListener('load', async () => {
  await document.fonts.ready;
  if (location.hash === '#results') alignResults(false);
});
window.addEventListener('hashchange', () => {
  if (location.hash === '#results') alignResults();
});
