'use strict';
// Qualitative figures use independent tabs so result model selection stays intact.
const qualitativeTabs = [...document.querySelectorAll('.qualitative-tabs [role="tab"]')];
const qualitativePanel = document.querySelector('#qualitative-panel');
const qualitativeIndicator = document.querySelector('.qualitative-tab-indicator');
const qualitativeFigures = {
  '25': ['qualitative'],
  '15': ['app_qual_p1_15', 'app_qual_p2_15'],
  '10': ['app_qual_p3_10', 'app_qual_p4_10'],
};
function positionQualitativeIndicator() {
  const tab = qualitativeTabs.find(item => item.getAttribute('aria-selected') === 'true');
  if (!tab || !qualitativeIndicator) return;
  Object.assign(qualitativeIndicator.style, {width: `${tab.offsetWidth}px`, height: `${tab.offsetHeight}px`, top: `${tab.offsetTop}px`, transform: `translateX(${tab.offsetLeft}px)`});
}
let qualitativeAnimation;
function selectQualitative(tab, focus = false) {
  qualitativeTabs.forEach(item => {
    const selected = item === tab;
    item.setAttribute('aria-selected', String(selected));
    item.tabIndex = selected ? 0 : -1;
  });
  if (focus) tab.focus();
  positionQualitativeIndicator();
  qualitativePanel.setAttribute('aria-labelledby', tab.id);
  const ratio = tab.dataset.ratio;
  const images = qualitativeFigures[ratio].map((stem, index) => {
    const link = document.createElement('a');
    link.href = `static/papers/${stem}.pdf`;
    link.style.cssText = 'display:block;flex:1 1 0;min-width:0;height:auto;';
    const image = document.createElement('img');
    image.src = `static/images/${stem}.png`;
    image.alt = `Qualitative comparison at ${ratio}% retention${ratio === '25' ? '' : `, example ${index + 1}`}`;
    image.loading = 'lazy';
    image.style.cssText = 'display:block;width:100%;height:auto;max-height:none;aspect-ratio:auto;object-fit:contain;';
    link.append(image);
    return link;
  });
  const caption = document.createElement('figcaption');
  caption.textContent = ratio === '25'
    ? 'Qualitative comparison of retained tokens and answers at 25% retention. ReLay adjusts the audio–video allocation for each input.'
    : `Qualitative comparisons of retained tokens and answers at ${ratio}% retention across SEATS, OmniPack, and ReLay.`;
  const gallery = document.createElement('div');
  gallery.className = 'qualitative-gallery';
  gallery.style.cssText = 'display:flex;flex-direction:row;flex-wrap:nowrap;align-items:flex-start;width:100%;height:auto;aspect-ratio:auto;gap:0;';
  gallery.append(...images);
  qualitativePanel.replaceChildren(gallery, caption);
  if (qualitativeAnimation) qualitativeAnimation.cancel();
  if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches && qualitativePanel.animate) {
    qualitativeAnimation = qualitativePanel.animate([{opacity: 0, transform: 'translateX(12px)'}, {opacity: 1, transform: 'translateX(0)'}], {duration: 250, easing: 'ease-out'});
  }
}
qualitativeTabs.forEach((tab, index) => {
  tab.addEventListener('click', () => selectQualitative(tab));
  tab.addEventListener('keydown', event => {
    const offsets = {ArrowRight: 1, ArrowLeft: -1};
    let next;
    if (event.key in offsets) next = (index + offsets[event.key] + qualitativeTabs.length) % qualitativeTabs.length;
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = qualitativeTabs.length - 1;
    else return;
    event.preventDefault();
    selectQualitative(qualitativeTabs[next], true);
  });
});
if (qualitativeIndicator) {
  if ('ResizeObserver' in window) new ResizeObserver(positionQualitativeIndicator).observe(qualitativeIndicator.parentElement);
  if (document.fonts) document.fonts.ready.then(positionQualitativeIndicator);
  positionQualitativeIndicator();
}
