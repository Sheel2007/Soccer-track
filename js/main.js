import { initDrillMode } from './drillMode.js';
import { initMatchMode } from './matchMode.js';
import { initHistory, renderHistory } from './history.js';

document.querySelectorAll('.tab').forEach((tab) => {
  tab.onclick = () => {
    document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t === tab));
    document.querySelectorAll('.view').forEach((v) => v.classList.toggle('active', v.id === 'view-' + tab.dataset.view));
    if (tab.dataset.view === 'history') renderHistory();
  };
});

initDrillMode();
initMatchMode();
initHistory();
