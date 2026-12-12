/* Draw the workflow connectors down to a fixed point in the viewport. */
(function () {
  'use strict';
  const workflow = document.getElementById('arch');
  if (!workflow) return;
  const connectors = [workflow, workflow.querySelector('.workflow-confirmation')];
  let frame = 0;

  function draw() {
    frame = 0;
    const line = window.innerHeight * 0.8;
    const progress = connectors.map(element => {
      const { top, height } = element.getBoundingClientRect();
      return height ? Math.min(100, Math.max(0, (line - top) / height * 100)) : 0;
    });
    connectors.forEach((element, index) => {
      element.style.setProperty('--workflow-progress', progress[index] + '%');
    });
  }

  function schedule() {
    if (!frame) frame = requestAnimationFrame(draw);
  }

  window.addEventListener('scroll', schedule, { passive: true });
  new ResizeObserver(schedule).observe(workflow);
  draw();
})();
