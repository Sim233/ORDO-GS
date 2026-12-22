(() => {
  'use strict';
  const config = window.ORDO_PAGE || {};
  document.querySelectorAll('[data-resource]').forEach(link => {
    const url = config[link.dataset.resource] || link.getAttribute('href');
    const showPending = link.dataset.showPending === 'true';
    link.hidden = !url && !showPending;
    if (url) {
      link.href = url;
      link.removeAttribute('aria-disabled');
      link.removeAttribute('tabindex');
      link.removeAttribute('title');
    } else if (showPending) {
      link.removeAttribute('href');
      link.setAttribute('aria-disabled', 'true');
      link.setAttribute('tabindex', '-1');
      link.title = 'Link coming soon';
    }
  });

  const diagnostics = {
    position: {
      storage: 4.7, observability: { n3dv: 97.6, selfcap: 97.0 },
      title: 'Small storage. High precision.',
      text: 'Positions occupy little storage but dominate normalized observability. Their rendering sensitivity motivates preserving high position precision.'
    },
    appearance: {
      storage: 70.3, observability: { n3dv: 0.00071, selfcap: 0.00030 },
      title: 'Most storage. Little rendering sensitivity.',
      text: 'Higher-order SH coefficients dominate storage but contribute little to normalized observability. This mismatch motivates a compact appearance representation.'
    },
    temporal: {
      storage: 3.2, observability: { n3dv: 1.8029, selfcap: 2.8149 },
      title: 'Compact coding for temporal parameters.',
      text: 'Rendered images are less sensitive to changes in time centers and durations, motivating low-rate temporal coding.'
    },
    other: {
      storage: 21.9, observability: { n3dv: 0.58, selfcap: 0.24 },
      text: 'Velocity, scale, rotation, base color (SH₀), and opacity.'
    }
  };
  let attribute = 'position';
  let dataset = 'n3dv';
  const formatShare = value => value < .01 ? value.toFixed(5).replace(/0+$/, '') + '%' : value.toFixed(value < 1 ? 2 : 1).replace(/\.?0+$/, '') + '%';
  function updateDiagnosis() {
    const d = diagnostics[attribute];
    const observability = d.observability[dataset];
    document.getElementById('storage-value').textContent = formatShare(d.storage);
    document.getElementById('observability-value').textContent = formatShare(observability);
    document.getElementById('storage-bar').style.width = `${d.storage}%`;
    document.getElementById('observability-bar').style.width = `${observability}%`;
    const title = document.getElementById('diagnosis-takeaway-title');
    title.hidden = !d.title;
    title.textContent = d.title || '';
    document.getElementById('diagnosis-takeaway-text').textContent = d.text;
  }
  function selectButton(button, selector) {
    document.querySelectorAll(selector).forEach(other => {
      const selected = other === button;
      other.classList.toggle('active', selected);
      other.setAttribute('aria-pressed', String(selected));
    });
  }
  document.querySelectorAll('[data-attribute]').forEach(button => button.addEventListener('click', () => {
    attribute = button.dataset.attribute;
    selectButton(button, '[data-attribute]');
    updateDiagnosis();
  }));
  document.querySelectorAll('[data-dataset]').forEach(button => button.addEventListener('click', () => {
    dataset = button.dataset.dataset;
    selectButton(button, '[data-dataset]');
    updateDiagnosis();
  }));

  const compare = document.getElementById('image-compare');
  const slider = document.getElementById('comparison-slider');
  compare.style.setProperty('--divider', `${slider.value}%`);
  slider.addEventListener('input', () => compare.style.setProperty('--divider', `${slider.value}%`));
  document.querySelectorAll('[data-comparison]').forEach(button => button.addEventListener('click', () => {
    const teacher = button.dataset.comparison === 'teacher';
    const name = teacher ? 'Teacher' : 'OMG4';
    const image = document.getElementById('comparison-left-image');
    image.src = `assets/corgi-${teacher ? 'teacher' : 'omg4'}.webp`;
    image.alt = `${name} rendering of the same corgi view`;
    document.getElementById('comparison-left-label').textContent = name;
    selectButton(button, '[data-comparison]');
  }));

  const scenes = {
    dance2: { stem: 'compare_dance2_c15_20fps', caption: 'Dance 2 · SelfCap · OMG4+interp.' },
    coffee: { stem: 'compare_coffee_martini_c0', caption: 'Coffee Martini · N3DV · Official OMG4 checkpoint' },
    dance1: { stem: 'compare_dance1_c15_20fps', caption: 'Dance 1 · SelfCap · OMG4+interp.' },
    corgi: { stem: 'compare_corgi1_c7_20fps', caption: 'Corgi 1 · SelfCap · OMG4+interp.' }
  };
  const video = document.getElementById('comparison-video');
  document.querySelectorAll('[data-scene]').forEach(button => button.addEventListener('click', () => {
    const scene = scenes[button.dataset.scene];
    video.pause();
    video.poster = `assets/${scene.stem}.webp`;
    video.querySelector('source').src = `assets/${scene.stem}.mp4`;
    video.querySelector('a').href = `assets/${scene.stem}.mp4`;
    video.load();
    document.getElementById('video-caption').textContent = scene.caption;
    selectButton(button, '[data-scene]');
  }));
  const observer = new IntersectionObserver(entries => {
    entries.forEach(entry => { if (!entry.isIntersecting) video.pause(); });
  }, { threshold: .05 });
  observer.observe(video);

  const viewer = document.getElementById('image-viewer');
  const viewerImage = document.getElementById('viewer-image');
  const viewerCanvas = viewer.querySelector('.image-viewer-canvas');
  const viewerStage = viewer.querySelector('.image-viewer-stage');
  const zoomOut = viewer.querySelector('[data-viewer-zoom="out"]');
  const zoomIn = viewer.querySelector('[data-viewer-zoom="in"]');
  let zoom = 1;
  let fitScale = 1;
  let opener = null;
  let previousOverflow = '';
  let previousPadding = '';
  let drag = null;

  function applyImageZoom(nextZoom, keepCenter = true) {
    const centerX = (viewerCanvas.scrollLeft + viewerCanvas.clientWidth / 2) / Math.max(1, viewerStage.scrollWidth);
    const centerY = (viewerCanvas.scrollTop + viewerCanvas.clientHeight / 2) / Math.max(1, viewerStage.scrollHeight);
    zoom = Math.max(1, Math.min(8, nextZoom));
    viewerImage.style.width = `${viewerImage.naturalWidth * fitScale * zoom}px`;
    viewerImage.style.height = `${viewerImage.naturalHeight * fitScale * zoom}px`;
    viewerCanvas.classList.toggle('is-zoomed', zoom > 1);
    zoomOut.disabled = zoom <= 1;
    zoomIn.disabled = zoom >= 8;
    if (keepCenter) {
      viewerCanvas.scrollLeft = centerX * viewerStage.scrollWidth - viewerCanvas.clientWidth / 2;
      viewerCanvas.scrollTop = centerY * viewerStage.scrollHeight - viewerCanvas.clientHeight / 2;
    }
  }

  function fitViewerImage() {
    if (!viewer.open || !viewerImage.naturalWidth) return;
    fitScale = Math.min(1,
      Math.max(1, viewerCanvas.clientWidth - 32) / viewerImage.naturalWidth,
      Math.max(1, viewerCanvas.clientHeight - 32) / viewerImage.naturalHeight);
    applyImageZoom(1, false);
    viewerCanvas.scrollLeft = 0;
    viewerCanvas.scrollTop = 0;
  }

  document.querySelectorAll('[data-image-viewer]').forEach(button => {
    button.addEventListener('click', () => {
      const image = button.querySelector('img');
      const source = button.dataset.fullImage || image.currentSrc || image.src;
      if (typeof viewer.showModal !== 'function') {
        window.open(source, '_blank', 'noopener');
        return;
      }
      if (viewer.open) return;
      opener = button;
      previousOverflow = document.body.style.overflow;
      previousPadding = document.body.style.paddingRight;
      const scrollbarWidth = window.innerWidth - document.documentElement.clientWidth;
      if (scrollbarWidth > 0) {
        document.body.style.paddingRight = `${parseFloat(getComputedStyle(document.body).paddingRight) + scrollbarWidth}px`;
      }
      document.body.style.overflow = 'hidden';
      viewerImage.alt = image.alt;
      viewerImage.src = source;
      viewer.showModal();
      viewerImage.decode().then(fitViewerImage).catch(fitViewerImage);
    });
  });

  viewer.querySelector('[data-viewer-close]').addEventListener('click', () => viewer.close());
  viewer.addEventListener('click', event => {
    if (event.target !== viewer) return;
    const bounds = viewer.getBoundingClientRect();
    if (event.clientX < bounds.left || event.clientX > bounds.right ||
        event.clientY < bounds.top || event.clientY > bounds.bottom) viewer.close();
  });
  viewer.addEventListener('close', () => {
    document.body.style.overflow = previousOverflow;
    document.body.style.paddingRight = previousPadding;
    viewerCanvas.classList.remove('is-dragging');
    drag = null;
    if (opener) opener.focus({ preventScroll: true });
  });
  viewer.querySelectorAll('[data-viewer-zoom]').forEach(button => {
    button.addEventListener('click', () => {
      if (button.dataset.viewerZoom === 'reset') fitViewerImage();
      else applyImageZoom(zoom * (button.dataset.viewerZoom === 'in' ? 1.5 : 1 / 1.5));
    });
  });
  window.addEventListener('resize', fitViewerImage);
  viewerCanvas.addEventListener('pointerdown', event => {
    if (event.pointerType !== 'mouse' || event.button !== 0 || zoom <= 1) return;
    drag = { x: event.clientX, y: event.clientY,
      left: viewerCanvas.scrollLeft, top: viewerCanvas.scrollTop };
    viewerCanvas.setPointerCapture(event.pointerId);
    viewerCanvas.classList.add('is-dragging');
    event.preventDefault();
  });
  viewerCanvas.addEventListener('pointermove', event => {
    if (!drag) return;
    viewerCanvas.scrollLeft = drag.left - (event.clientX - drag.x);
    viewerCanvas.scrollTop = drag.top - (event.clientY - drag.y);
  });
  function endImageDrag(event) {
    if (viewerCanvas.hasPointerCapture(event.pointerId)) viewerCanvas.releasePointerCapture(event.pointerId);
    viewerCanvas.classList.remove('is-dragging');
    drag = null;
  }
  viewerCanvas.addEventListener('pointerup', endImageDrag);
  viewerCanvas.addEventListener('pointercancel', endImageDrag);

  document.getElementById('copy-citation').addEventListener('click', async () => {
    const text = document.getElementById('bibtex').textContent;
    const status = document.getElementById('copy-status');
    try {
      let copied = false;
      if (navigator.clipboard && window.isSecureContext) {
        try {
        await navigator.clipboard.writeText(text);
          copied = true;
        } catch (_) {}
      }
      if (!copied) {
        const area = document.createElement('textarea');
        area.value = text;
        area.style.position = 'fixed';
        area.style.opacity = '0';
        document.body.append(area);
        area.select();
        copied = document.execCommand('copy');
        area.remove();
        if (!copied) throw new Error('Copy not available');
      }
      status.textContent = 'Citation copied.';
    } catch (_) {
      status.textContent = 'Select the BibTeX above to copy it.';
    }
  });
})();
