(() => {
  for (const trace of document.querySelectorAll('[data-trace]')) {
    const frames = [...trace.querySelectorAll('[data-step]')];
    const controls = trace.querySelector('.trace-controls');
    const status = trace.querySelector('[data-step-status]');
    const back = controls.querySelector('[data-back]');
    const next = controls.querySelector('[data-next]');
    const last = frames.length - 1;
    let step = 0;

    function draw(animate) {
      for (const [i, frame] of frames.entries()) {
        frame.hidden = i !== step;
        frame.classList.toggle('trace-motion', i === step && animate);
      }
      back.setAttribute('aria-disabled', String(step === 0));
      next.setAttribute('aria-disabled', String(step === last));
      const announcement = document.createElement('span');
      announcement.className = 'sr-only';
      announcement.textContent = ` · ${frames[step].querySelector('h4').textContent}`;
      status.replaceChildren(`Шаг ${step + 1} из ${frames.length}`, announcement);
    }

    function move(target) {
      if (target < 0 || target > last) return;
      const forward = target > step;
      step = target;
      draw(forward);
    }

    back.addEventListener('click', () => move(step - 1));
    next.addEventListener('click', () => move(step + 1));
    draw(false);
    trace.dataset.ready = '';
    controls.hidden = false;
  }
})();
