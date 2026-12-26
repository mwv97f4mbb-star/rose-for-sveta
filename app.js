(() => {
  "use strict";

  const video = document.getElementById("rose-video");
  const orbitEl = document.getElementById("orbit");
  const cardEl = document.getElementById("card");
  const cardPhrase = document.getElementById("card-phrase");
  const cardNameRu = document.getElementById("card-name-ru");
  const cardNameNative = document.getElementById("card-name-native");
  const randomBtn = document.getElementById("random-btn");
  const burstEl = document.getElementById("rose-burst");
  const hintEl = document.getElementById("hint");
  const introEl = document.getElementById("intro");
  const playBtn = document.getElementById("play-btn");
  const stageEl = document.getElementById("stage");

  const CARD_HOLD_MS = 4300; // 4.3 c на экране + 0.85 c растворения
  const RTL_RE = /[\u0591-\u08FF\uFB1D-\uFDFD]/;

  let languages = [];
  let slots = [];
  let slotCount = 0;
  let perimeter = 0;
  let lut = []; // равномерные по длине дуги точки эллипса {x, y, alpha}
  const LUT_N = 1440;

  let centerX = 0;
  let centerY = 0;
  let radiusX = 0;
  let radiusY = 0;
  let ringVisible = false;

  let cardTimer = 0;
  let burstTimer = 0;
  let lastRandomIdx = -1;
  let nextAssignCursor = 0;
  let interacted = false;
  let started = false;
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function ensureVideoPlay() {
    if (!started || !video || !video.paused) return;
    const p = video.play();
    if (p && typeof p.catch === "function") p.catch(() => {});
  }

  document.addEventListener("pointerdown", ensureVideoPlay, { passive: true });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) ensureVideoPlay();
  });

  function startExperience() {
    if (started) return;
    started = true;
    introEl.classList.add("gone");
    setTimeout(() => introEl.remove(), 950);
    stageEl.classList.add("started");
    try {
      video.currentTime = 0;
    } catch (e) {}
    if (video.readyState === 0) {
      video.addEventListener("loadedmetadata", () => {
        video.currentTime = 0;
        ensureVideoPlay();
      }, { once: true });
    }
    ensureVideoPlay();
  }

  playBtn.addEventListener("click", startExperience);

  // Скриптовый RTL для dir="rtl" в карточке, чтобы знаки препинания вставали верно
  function applyDirection(el, text) {
    el.dir = RTL_RE.test(text) ? "rtl" : "auto";
  }

  function buildEllipseLUT(cx, cy, rx, ry) {
    const pts = new Array(LUT_N + 1);
    let cum = 0;
    let prev = null;
    for (let i = 0; i <= LUT_N; i++) {
      const alpha = (i / LUT_N) * Math.PI * 2;
      const x = cx + rx * Math.cos(alpha);
      const y = cy + ry * Math.sin(alpha);
      if (prev) cum += Math.hypot(x - prev.x, y - prev.y);
      pts[i] = { x, y, alpha, cum };
      prev = pts[i];
    }
    perimeter = cum;
    // Нормализованная таблица: индекс по прогрессу дуги [0..LUT_N)
    lut = new Array(LUT_N);
    let j = 0;
    for (let i = 0; i < LUT_N; i++) {
      const target = (i / LUT_N) * perimeter;
      while (j < LUT_N - 1 && pts[j + 1].cum < target) j++;
      const a = pts[j];
      const b = pts[j + 1];
      const span = b.cum - a.cum || 1;
      const t = Math.min(1, Math.max(0, (target - a.cum) / span));
      const alpha = a.alpha + (b.alpha - a.alpha) * t;
      lut[i] = { x: cx + rx * Math.cos(alpha), y: cy + ry * Math.sin(alpha), alpha };
    }
    return lut;
  }

  function sampleLUT(progress) {
    // progress в [0, 1)
    const f = ((progress % 1) + 1) % 1 * LUT_N;
    const i0 = Math.floor(f) % LUT_N;
    const i1 = (i0 + 1) % LUT_N;
    const t = f - Math.floor(f);
    const a = lut[i0];
    const b = lut[i1];
    let da = b.alpha - a.alpha;
    if (da < 0) da += Math.PI * 2;
    return {
      x: a.x + (b.x - a.x) * t,
      y: a.y + (b.y - a.y) * t,
      alpha: (a.alpha + da * t) % (Math.PI * 2),
    };
  }

  function wrapAngleDiff(a, b) {
    let d = a - b;
    while (d > Math.PI) d -= Math.PI * 2;
    while (d < -Math.PI) d += Math.PI * 2;
    return d;
  }

  const BACK_ALPHA = Math.PI * 1.5; // верх эллипса (дальняя сторона кольца)

  function styleChipColor(chip) {
    const hue = chip.hue;
    chip.el.style.color = `hsl(${hue}, 95%, 84%)`;
    chip.el.style.textShadow = `0 0 10px hsla(${hue}, 95%, 68%, 0.85), 0 0 26px hsla(${hue}, 95%, 58%, 0.45), 0 2px 8px rgba(0,0,0,0.85)`;
  }

  function assignLanguageToChip(chip, langIdx) {
    chip.langIdx = langIdx;
    const item = languages[langIdx];
    chip.el.textContent = item.phrase;
    chip.el.dir = RTL_RE.test(item.phrase) ? "rtl" : "auto";
    chip.el.lang = item.iso;
    chip.el.setAttribute("aria-label", `${item.name_ru}: ${item.phrase}`);
    chip.el.dataset.lang = item.iso;
    chip.w = chip.el.offsetWidth;
    chip.h = chip.el.offsetHeight;
  }

  function nextLanguageInCycle() {
    const idx = nextAssignCursor % languages.length;
    nextAssignCursor++;
    return idx;
  }

  function layoutRing() {
    if (!languages.length) return;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const isNarrow = vw < 700;

    centerX = vw * 0.5;
    centerY = vh * (isNarrow ? 0.37 : 0.355);
    radiusY = isNarrow ? Math.min(vh * 0.23, 230) : Math.min(vh * 0.27, 290);
    radiusX = isNarrow ? vw * 0.38 : Math.min(vw * 0.35, 640);

    buildEllipseLUT(centerX, centerY, radiusX, radiusY);

    // Число слотов подбираем так, чтобы между фразами оставался зазор (без наложений на телефоне)
    const minSpacing = isNarrow ? 158 : 176;
    const desired = Math.max(6, Math.min(isNarrow ? 14 : 22, Math.floor(perimeter / minSpacing)));

    if (desired !== slotCount || slots.length === 0) {
      slotCount = desired;
      orbitEl.innerHTML = "";
      slots = [];
      for (let i = 0; i < slotCount; i++) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "phrase-chip";
        const chip = {
          el: btn,
          hue: Math.floor((i * 137.508) % 360),
          langIdx: 0,
          baseProgress: i / slotCount,
          progress: 0,
          prevAlpha: BACK_ALPHA - 0.01,
        };
        styleChipColor(chip);
        assignLanguageToChip(chip, nextLanguageInCycle());
        btn.addEventListener("click", () => onChipClick(chip));
        orbitEl.appendChild(btn);
        slots.push(chip);
      }
    } else {
      for (let i = 0; i < slots.length; i++) {
        slots[i].baseProgress = i / slots.length;
        slots[i].progress = slots[i].baseProgress;
      }
    }

    // Уточняем Rx по самой широкой фразе на кольце, чтобы фразы не обрезались краем экрана
    let maxHalfW = 0;
    for (const chip of slots) {
      chip.w = chip.el.offsetWidth;
      chip.h = chip.el.offsetHeight;
      if (chip.w * 0.5 > maxHalfW) maxHalfW = chip.w * 0.5;
    }
    const maxRx = vw * 0.5 - maxHalfW - 6;
    if (radiusX > maxRx || isNarrow) {
      radiusX = Math.max(72, Math.min(radiusX, maxRx));
      buildEllipseLUT(centerX, centerY, radiusX, radiusY);
    }
    ringVisible = true;
  }

  function onChipClick(chip) {
    markInteracted();
    chip.el.classList.remove("flash");
    void chip.el.offsetWidth; // перезапуск CSS-анимации вспышки
    chip.el.classList.add("flash");
    const item = languages[chip.langIdx];
    showCard(item);
  }

  function markInteracted() {
    if (interacted) return;
    interacted = true;
    hintEl.classList.add("hidden");
  }

  function showCard(item) {
    cardPhrase.textContent = item.phrase;
    cardPhrase.lang = item.iso;
    applyDirection(cardPhrase, item.phrase);
    cardNameRu.textContent = item.name_ru;
    cardNameNative.textContent = item.name_native;
    cardNameNative.lang = item.iso;

    cardEl.classList.remove("visible");
    void cardEl.offsetWidth;
    cardEl.classList.add("visible");

    clearTimeout(cardTimer);
    cardTimer = setTimeout(() => {
      cardEl.classList.remove("visible");
    }, CARD_HOLD_MS);
  }

  function triggerBurst() {
    burstEl.classList.remove("active");
    void burstEl.offsetWidth;
    burstEl.classList.add("active");
    clearTimeout(burstTimer);
    burstTimer = setTimeout(() => burstEl.classList.remove("active"), 220);
  }

  function spawnFloatingFlash(text, hue) {
    const el = document.createElement("div");
    el.className = "float-flash";
    el.textContent = text;
    el.dir = RTL_RE.test(text) ? "rtl" : "auto";
    el.style.color = `hsl(${hue}, 95%, 85%)`;
    el.style.textShadow = `0 0 18px hsla(${hue}, 95%, 70%, 0.95), 0 0 40px rgba(255, 77, 109, 0.6)`;
    orbitEl.appendChild(el);
    setTimeout(() => el.remove(), 1600);
  }

  function chooseRandom() {
    markInteracted();
    if (!languages.length) return;
    let idx = Math.floor(Math.random() * languages.length);
    if (languages.length > 1) {
      while (idx === lastRandomIdx) idx = Math.floor(Math.random() * languages.length);
    }
    lastRandomIdx = idx;
    const item = languages[idx];

    // Если эта фраза сейчас на кольце — вспыхнёт именно она; иначе вспышка в центре розы
    let foundOnRing = false;
    for (const chip of slots) {
      if (chip.langIdx === idx) {
        chip.el.classList.remove("flash");
        void chip.el.offsetWidth;
        chip.el.classList.add("flash");
        foundOnRing = true;
      }
    }
    if (!foundOnRing) {
      spawnFloatingFlash(item.phrase, Math.floor(Math.random() * 360));
    }

    randomBtn.classList.remove("pulse");
    void randomBtn.offsetWidth;
    randomBtn.classList.add("pulse");
    triggerBurst();
    showCard(item);
  }

  randomBtn.addEventListener("click", chooseRandom);

  // Движение кольца через общую фазу прогресса (равномерная скорость по дуге)
  const DRIFT_SECONDS = 96; // полный оборот кольца — медленно и плавно
  let lastTs = 0;
  let driftProgress = 0;

  function tick(ts) {
    requestAnimationFrame(tick);
    if (!started || !ringVisible || !languages.length) {
      lastTs = ts;
      return;
    }
    const dt = lastTs ? Math.min(0.1, (ts - lastTs) / 1000) : 0;
    lastTs = ts;
    driftProgress += dt / (reducedMotion ? DRIFT_SECONDS * 4 : DRIFT_SECONDS);

    for (let i = 0; i < slots.length; i++) {
      const chip = slots[i];
      chip.progress = (chip.baseProgress + driftProgress) % 1;
      const p = sampleLUT(chip.progress);

      // Переназначение фразы строго на дальней стороне кольца в момент нулевой видимости
      if (!chip.ready) {
        chip.prevAlpha = p.alpha;
        chip.ready = true;
      }
      const crossed = chip.prevAlpha < BACK_ALPHA && p.alpha >= BACK_ALPHA && (p.alpha - chip.prevAlpha) < Math.PI;
      if (crossed) {
        assignLanguageToChip(chip, nextLanguageInCycle());
      }
      chip.prevAlpha = p.alpha;

      const sinA = Math.sin(p.alpha); // -1 далеко сзади, +1 близко спереди
      const depthNorm = (sinA + 1) * 0.5; // 0..1
      const scale = 0.78 + 0.30 * depthNorm;
      const distSeam = Math.abs(wrapAngleDiff(p.alpha, BACK_ALPHA));
      const seamT = Math.min(1, Math.max(0, distSeam / 0.34));
      const seamSmooth = seamT * seamT * (3 - 2 * seamT);
      const opacity = (0.34 + 0.66 * depthNorm) * (0.03 + 0.97 * seamSmooth);
      const zIndex = 3 + Math.round(depthNorm * 40);

      const x = p.x - (chip.w || chip.el.offsetWidth) * 0.5;
      const y = p.y - (chip.h || chip.el.offsetHeight) * 0.5;

      chip.el.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0) scale(${scale.toFixed(3)})`;
      chip.el.style.opacity = opacity.toFixed(3);
      chip.el.style.zIndex = String(zIndex);
      chip.el.style.pointerEvents = depthNorm < 0.22 ? "none" : "auto";
      chip.el.tabIndex = depthNorm < 0.25 ? -1 : 0;
    }
  }

  let resizeTimer = 0;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(layoutRing, 120);
  });

  async function init() {
    try {
      const res = await fetch("languages.json", { cache: "force-cache" });
      if (!res.ok) throw new Error("HTTP " + res.status);
      const data = await res.json();
      if (!Array.isArray(data) || !data.length) throw new Error("empty languages.json");
      languages = data;
      layoutRing();
      // Первый кадр синхронно до старта анимации, чтобы кольцо не «прыгало» из угла
      tick(performance.now());
    } catch (err) {
      console.error("Не удалось загрузить languages.json:", err);
      hintEl.textContent = "не удалось загрузить список языков";
    }
  }

  init();
})();
