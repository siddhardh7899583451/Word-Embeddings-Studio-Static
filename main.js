/* Word Embeddings Studio — 100% Static Browser Simulation */
(function () {
  "use strict";

  // ==================== 37-SENTENCE MULTI-DOMAIN CORPUS ====================
  const CORPUS = [
    ["the", "king", "rules", "the", "royal", "kingdom", "with", "power"],
    ["the", "queen", "rules", "the", "royal", "kingdom", "with", "wisdom"],
    ["the", "prince", "is", "the", "son", "of", "the", "king", "and", "queen"],
    ["the", "princess", "is", "the", "daughter", "of", "the", "royal", "family"],
    ["a", "man", "is", "an", "adult", "male", "human"],
    ["a", "woman", "is", "an", "adult", "female", "human"],
    ["the", "emperor", "leads", "the", "mighty", "empire", "with", "authority"],
    ["the", "empress", "rules", "beside", "the", "emperor", "with", "grace"],

    ["python", "is", "a", "popular", "programming", "language", "for", "ai"],
    ["javascript", "is", "a", "versatile", "programming", "language", "for", "web"],
    ["java", "is", "a", "robust", "programming", "language", "for", "enterprise"],
    ["software", "developers", "write", "clean", "code", "and", "algorithms"],
    ["machine", "learning", "and", "deep", "learning", "use", "neural", "networks"],
    ["cloud", "servers", "host", "databases", "and", "microservices"],
    ["artificial", "intelligence", "and", "neural", "networks", "transform", "technology"],

    ["the", "doctor", "cures", "sick", "patients", "in", "the", "hospital"],
    ["the", "nurse", "helps", "the", "doctor", "treat", "patients"],
    ["the", "surgeon", "performs", "complex", "surgery", "in", "the", "hospital", "clinic"],
    ["medicine", "helps", "patients", "recover", "from", "disease", "and", "sickness"],
    ["healthcare", "workers", "provide", "medical", "treatment", "in", "the", "clinic"],

    ["apple", "is", "a", "delicious", "and", "healthy", "red", "fruit"],
    ["banana", "is", "a", "sweet", "and", "tasty", "yellow", "fruit"],
    ["orange", "and", "mango", "are", "juicy", "tropical", "fruits"],
    ["strawberry", "is", "a", "sweet", "berry", "and", "delicious", "fruit"],
    ["farmers", "grow", "fresh", "fruits", "and", "vegetables", "on", "the", "farm"],

    ["paris", "is", "the", "romantic", "capital", "city", "of", "france"],
    ["london", "is", "the", "historic", "capital", "city", "of", "england"],
    ["tokyo", "is", "the", "vibrant", "capital", "city", "of", "japan"],
    ["rome", "is", "the", "ancient", "capital", "city", "of", "italy"],

    ["the", "dog", "is", "a", "loyal", "pet", "and", "puppy", "is", "its", "young"],
    ["the", "cat", "is", "a", "playful", "pet", "and", "kitten", "is", "its", "young"],
    ["the", "lion", "is", "the", "mighty", "king", "of", "the", "forest", "animals"],
    ["the", "tiger", "is", "a", "fierce", "predator", "in", "the", "wild", "forest"],

    ["the", "pilot", "flies", "the", "airplane", "through", "the", "sky"],
    ["the", "captain", "navigates", "the", "ship", "across", "the", "ocean"],
    ["the", "driver", "drives", "the", "car", "along", "the", "road"],
    ["the", "astronaut", "pilots", "the", "spaceship", "into", "outer", "space"]
  ];

  // Semantic categories & structured word attributes for coherent vector spaces
  const CATEGORY_GROUPS = {
    Royalty: ["king", "queen", "prince", "princess", "man", "woman", "emperor", "empress", "royal", "kingdom", "empire", "son", "daughter"],
    Tech: ["python", "javascript", "java", "programming", "language", "ai", "software", "developers", "code", "algorithms", "machine", "learning", "deep", "neural", "networks", "cloud", "servers", "databases", "microservices", "technology"],
    Medical: ["doctor", "nurse", "surgeon", "patients", "hospital", "clinic", "medicine", "surgery", "disease", "sickness", "healthcare", "treatment"],
    Food: ["apple", "banana", "orange", "mango", "strawberry", "berry", "fruit", "fruits", "vegetables", "sweet", "fresh", "farm"],
    Capitals: ["paris", "france", "london", "england", "tokyo", "japan", "rome", "italy", "capital", "city"],
    Animals: ["dog", "puppy", "cat", "kitten", "lion", "tiger", "pet", "animals", "forest", "wild", "predator"],
    Professions: ["pilot", "airplane", "sky", "captain", "ship", "ocean", "driver", "car", "road", "astronaut", "spaceship", "space"]
  };

  const CATEGORY_COLORS = {
    Royalty: "#c084fc",
    Tech: "#38bdf8",
    Medical: "#34d399",
    Food: "#fbbf24",
    Capitals: "#f472b6",
    Animals: "#fb7185",
    Professions: "#818cf8"
  };

  // Explicit relational trait weights to ensure linear analogy arithmetic works accurately
  // Axes: [0..6]=7 categories, [7]=gender(-1 male,+1 female), [8]=youth(+1 young), [9]=capital(+1 city,-1 country),
  // [10..13]=France,England,Japan,Italy, [14..17]=species/vehicle sub-axes, [18..31]=hash/cooccur dims
  const DIM = 32;

  const WORD_TRAITS = {
    king: { 0: 2.4, 7: -0.65, 14: 1.8 },
    queen: { 0: 2.4, 7: 0.65, 14: 1.8 },
    prince: { 0: 2.0, 7: -0.65, 8: 1.1, 14: 0.9 },
    princess: { 0: 2.0, 7: 0.65, 8: 1.1, 14: 0.9 },
    man: { 0: 0.8, 7: -1.5 },
    woman: { 0: 0.8, 7: 1.5 },
    son: { 0: 1.1, 7: -1.1, 8: 1.0 },
    daughter: { 0: 1.1, 7: 1.1, 8: 1.0 },
    emperor: { 0: 2.1, 7: -0.65, 14: 1.1 },
    empress: { 0: 2.1, 7: 0.65, 14: 1.1 },

    paris: { 4: 2.0, 9: 1.5, 10: 1.8 },
    france: { 4: 2.0, 9: -1.5, 10: 1.8 },
    london: { 4: 2.0, 9: 1.5, 11: 1.8 },
    england: { 4: 2.0, 9: -1.5, 11: 1.8 },
    tokyo: { 4: 2.0, 9: 1.5, 12: 1.8 },
    japan: { 4: 2.0, 9: -1.5, 12: 1.8 },
    rome: { 4: 2.0, 9: 1.5, 13: 1.8 },
    italy: { 4: 2.0, 9: -1.5, 13: 1.8 },

    dog: { 5: 2.2, 8: -0.9, 15: 1.4 },
    puppy: { 5: 2.2, 8: 1.5, 15: 1.4 },
    cat: { 5: 2.2, 8: -0.9, 16: 1.4 },
    kitten: { 5: 2.2, 8: 1.5, 16: 1.4 },
    lion: { 5: 2.1, 17: 1.2 },
    tiger: { 5: 2.1, 17: 1.1 }
  };

  function hashStr(str) {
    let h = 2166136261;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function normalizeVec(v) {
    let s = 0;
    for (let i = 0; i < v.length; i++) s += v[i] * v[i];
    const n = Math.sqrt(s) || 1e-12;
    const out = new Float32Array(v.length);
    for (let i = 0; i < v.length; i++) out[i] = v[i] / n;
    return out;
  }

  function cosineSim(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s; // vectors are already L2-normalized
  }

  function getCategory(word) {
    for (const [cat, words] of Object.entries(CATEGORY_GROUPS)) {
      if (words.includes(word)) return cat;
    }
    return "General";
  }

  const VOCAB = Array.from(new Set(Object.values(CATEGORY_GROUPS).flat())).sort();

  // Extract FastText character n-grams (<word> with n=3..5)
  function extractNgrams(word) {
    const padded = `<${word.toLowerCase()}>`;
    const grams = [];
    for (let n = 3; n <= 5; n++) {
      for (let i = 0; i <= padded.length - n; i++) {
        grams.push(padded.slice(i, i + n));
      }
    }
    if (grams.length === 0) grams.push(padded);
    return Array.from(new Set(grams));
  }

  // Build base vector + model-specific characteristics
  function buildSemanticBase(word) {
    const v = new Float32Array(DIM);
    const catList = Object.keys(CATEGORY_GROUPS);
    const cat = getCategory(word);
    const catIdx = catList.indexOf(cat);
    if (catIdx >= 0) v[catIdx] += 2.1;

    const traits = WORD_TRAITS[word];
    if (traits) {
      for (const [dimIdx, val] of Object.entries(traits)) {
        v[parseInt(dimIdx, 10)] += val;
      }
    }

    // Small deterministic word signature in dims 18..31
    const rng = mulberry32(hashStr(word));
    for (let d = 18; d < DIM; d++) {
      v[d] += (rng() - 0.5) * 0.55;
    }
    return v;
  }

  // Precompute co-occurrence matrix from CORPUS for GloVe + Co-occurrence Explorer
  function computeCooccurrence(windowSize) {
    const mat = {};
    VOCAB.forEach((w) => { mat[w] = {}; });
    for (const sent of CORPUS) {
      for (let i = 0; i < sent.length; i++) {
        const w = sent[i];
        if (!mat[w]) continue;
        const start = Math.max(0, i - windowSize);
        const end = Math.min(sent.length - 1, i + windowSize);
        for (let j = start; j <= end; j++) {
          if (i === j) continue;
          const ctx = sent[j];
          if (!mat[ctx]) continue;
          const dist = Math.abs(i - j);
          mat[w][ctx] = (mat[w][ctx] || 0) + 1 / dist;
        }
      }
    }
    return mat;
  }

  const BASE_COOC = computeCooccurrence(3);
  const MODELS = { word2vec: {}, glove: {}, fasttext: {} };
  const VOCAB_NGRAMS = {};

  function buildAllModels() {
    VOCAB.forEach((w) => {
      VOCAB_NGRAMS[w] = extractNgrams(w);
      const base = buildSemanticBase(w);

      // Word2Vec: base + skip-gram local noise perturbation
      const w2v = new Float32Array(base);
      const r1 = mulberry32(hashStr("w2v_" + w));
      for (let d = 18; d < DIM; d++) w2v[d] += (r1() - 0.5) * 0.35;
      MODELS.word2vec[w] = normalizeVec(w2v);

      // GloVe: incorporates global co-occurrence neighborhood smoothing
      const glv = new Float32Array(base);
      const coRow = BASE_COOC[w] || {};
      let coWeight = 0;
      for (const [ctx, cnt] of Object.entries(coRow)) {
        const ctxBase = buildSemanticBase(ctx);
        const alpha = Math.min(1, cnt / 3) * 0.16;
        for (let d = 0; d < DIM; d++) glv[d] += ctxBase[d] * alpha;
        coWeight += alpha;
      }
      if (coWeight > 0) {
        const r2 = mulberry32(hashStr("glove_" + w));
        for (let d = 18; d < DIM; d++) glv[d] += (r2() - 0.5) * 0.25;
      }
      MODELS.glove[w] = normalizeVec(glv);

      // FastText: base + subword n-gram signature
      const ft = new Float32Array(base);
      VOCAB_NGRAMS[w].forEach((g) => {
        const rg = mulberry32(hashStr("ft_" + g));
        for (let d = 18; d < DIM; d++) ft[d] += (rg() - 0.5) * 0.08;
      });
      MODELS.fasttext[w] = normalizeVec(ft);
    });
  }

  buildAllModels();

  // FastText OOV recovery via shared character n-grams + edit-similarity fallback
  function getFastTextVector(word) {
    const clean = word.toLowerCase().trim();
    if (MODELS.fasttext[clean]) {
      return { vec: MODELS.fasttext[clean], inVocab: true, ngrams: VOCAB_NGRAMS[clean], matchedWords: [] };
    }
    const qGrams = extractNgrams(clean);
    const qSet = new Set(qGrams);

    const scoredAnchors = VOCAB.map((vw) => {
      const vGrams = VOCAB_NGRAMS[vw];
      let overlap = 0;
      for (const g of vGrams) if (qSet.has(g)) overlap++;
      // Also check prefix/consonant skeleton overlap for short typos like "kng" -> "king"
      const skeletonMatch = vw.replace(/[aeiou]/g, "") === clean.replace(/[aeiou]/g, "") ? 2.5 : 0;
      const prefixMatch = vw.slice(0, 2) === clean.slice(0, 2) ? 1.2 : 0;
      const score = overlap + skeletonMatch + prefixMatch;
      return { word: vw, score, overlap };
    }).filter((x) => x.score > 0).sort((a, b) => b.score - a.score).slice(0, 4);

    const vec = new Float32Array(DIM);
    if (scoredAnchors.length > 0) {
      scoredAnchors.forEach((a) => {
        const av = MODELS.fasttext[a.word];
        for (let d = 0; d < DIM; d++) vec[d] += av[d] * a.score;
      });
    } else {
      qGrams.forEach((g) => {
        const rg = mulberry32(hashStr("ft_" + g));
        for (let d = 0; d < DIM; d++) vec[d] += (rg() - 0.5);
      });
    }

    return {
      vec: normalizeVec(vec),
      inVocab: false,
      ngrams: qGrams,
      matchedWords: scoredAnchors
    };
  }

  function findNearest(modelKey, targetVec, topK = 5, excludeWords = []) {
    const excl = new Set(excludeWords.map((w) => w.toLowerCase()));
    return VOCAB
      .filter((w) => !excl.has(w))
      .map((w) => ({
        word: w,
        category: getCategory(w),
        score: cosineSim(targetVec, MODELS[modelKey][w])
      }))
      .sort((a, b) => b.score - a.score)
      .slice(0, topK);
  }

  // ==================== 2D PCA PROJECTION ====================
  function projectModel2D(modelKey) {
    const words = VOCAB;
    const vecs = words.map((w) => MODELS[modelKey][w]);
    const n = vecs.length;
    const mean = new Float32Array(DIM);
    for (const v of vecs) for (let d = 0; d < DIM; d++) mean[d] += v[d] / n;
    const centered = vecs.map((v) => {
      const c = new Float32Array(DIM);
      for (let d = 0; d < DIM; d++) c[d] = v[d] - mean[d];
      return c;
    });

    function powerPC(deflate) {
      let w = new Float32Array(DIM);
      for (let d = 0; d < DIM; d++) w[d] = Math.cos((d + 1) * 0.43 + (deflate ? 1.9 : 0));
      w = normalizeVec(w);
      for (let it = 0; it < 20; it++) {
        const nxt = new Float32Array(DIM);
        for (const c of centered) {
          let proj = 0;
          for (let d = 0; d < DIM; d++) proj += c[d] * w[d];
          for (let d = 0; d < DIM; d++) nxt[d] += proj * c[d];
        }
        if (deflate) {
          let ov = 0;
          for (let d = 0; d < DIM; d++) ov += nxt[d] * deflate[d];
          for (let d = 0; d < DIM; d++) nxt[d] -= ov * deflate[d];
        }
        w = normalizeVec(nxt);
      }
      return w;
    }

    const pc1 = powerPC(null);
    const pc2 = powerPC(pc1);

    return words.map((word, idx) => {
      let x = 0, y = 0;
      for (let d = 0; d < DIM; d++) {
        x += centered[idx][d] * pc1[d];
        y += centered[idx][d] * pc2[d];
      }
      return { word, category: getCategory(word), x, y };
    });
  }

  // ==================== NAVIGATION ====================
  const MODULE_META = {
    neighbors: {
      title: "Tri-Model Nearest Neighbors Explorer",
      subtitle: "Compare Word2Vec, GloVe, and FastText neighborhoods side-by-side"
    },
    analogy: {
      title: "Vector Arithmetic & Analogies Lab",
      subtitle: "Solve linear word analogies (A − B + C) and inspect 2D vector offsets"
    },
    oov: {
      title: "OOV & Typo Stress Tester",
      subtitle: "Observe how FastText recovers unseen words via character n-grams while Word2Vec & GloVe fail"
    },
    pca: {
      title: "2D PCA Semantic Space Projector",
      subtitle: "Explore clustered word neighborhoods across 7 semantic domains"
    },
    cooccur: {
      title: "GloVe Co-occurrence Matrix Explorer",
      subtitle: "Inspect live window-weighted co-occurrence counts across the 37-sentence corpus"
    },
    learn: {
      title: "Learning Center & Self-Test",
      subtitle: "Word2Vec vs GloVe vs FastText theory, static limitations, and interactive quiz"
    }
  };

  function setupNavigation() {
    const sidebar = document.getElementById("sidebar");
    const backdrop = document.getElementById("sidebarBackdrop");
    const menuBtn = document.getElementById("menuToggle");

    function closeMenu() {
      sidebar.classList.remove("open");
      backdrop.classList.remove("show");
    }

    menuBtn.addEventListener("click", () => {
      sidebar.classList.toggle("open");
      backdrop.classList.toggle("show");
    });
    backdrop.addEventListener("click", closeMenu);

    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mod = btn.dataset.module;
        document.querySelectorAll(".nav-item").forEach((b) => {
          b.classList.remove("active");
          b.setAttribute("aria-selected", "false");
        });
        btn.classList.add("active");
        btn.setAttribute("aria-selected", "true");

        document.querySelectorAll(".module").forEach((m) => m.classList.remove("active"));
        document.getElementById(`module-${mod}`).classList.add("active");

        document.getElementById("moduleTitle").textContent = MODULE_META[mod].title;
        document.getElementById("moduleSubtitle").textContent = MODULE_META[mod].subtitle;
        closeMenu();

        if (mod === "pca") drawPcaScatter();
        if (mod === "cooccur") drawCooccurrenceHeatmap();
        if (mod === "analogy") runAnalogySolver();
      });
    });
  }

  // ==================== 1. TRI-MODEL NEIGHBORS ====================
  let nnChart = null;

  function runNeighborsQuery() {
    const word = document.getElementById("nnInput").value.trim().toLowerCase();
    const topK = parseInt(document.getElementById("nnTopK").value, 10) || 5;
    const status = document.getElementById("nnStatusLine");

    const inVocab = VOCAB.includes(word);
    if (!word) return;

    const specs = [
      { key: "word2vec", label: "Word2Vec (Skip-Gram)", dot: "dot-w2v", bar: "bar-fill-w2v" },
      { key: "glove", label: "GloVe (Co-occurrence)", dot: "dot-glove", bar: "bar-fill-glove" },
      { key: "fasttext", label: "FastText (Subword n-grams)", dot: "dot-fasttext", bar: "bar-fill-fasttext" }
    ];

    status.innerHTML = inVocab
      ? `Querying <strong>"${escapeHtml(word)}"</strong> (Category: <span class="mono-inline">${getCategory(word)}</span> · ${VOCAB.length}-word vocabulary).`
      : `<strong>"${escapeHtml(word)}"</strong> is Out-of-Vocabulary (OOV). Word2Vec &amp; GloVe cannot embed it; FastText reconstructs it via character n-grams.`;

    const modelResults = {};
    document.getElementById("nnColumnsGrid").innerHTML = specs.map((sp) => {
      if (!inVocab && sp.key !== "fasttext") {
        modelResults[sp.key] = [];
        return `
          <div class="card">
            <div class="card-header"><h3><span class="model-head-dot ${sp.dot}"></span> ${sp.label}</h3></div>
            <div class="oov-fail"><strong>[OOV Error]</strong> "${escapeHtml(word)}" is not in the fixed vocabulary lookup table.</div>
          </div>
        `;
      }
      const vec = sp.key === "fasttext" ? getFastTextVector(word).vec : MODELS[sp.key][word];
      const neighbors = findNearest(sp.key, vec, topK, inVocab ? [word] : []);
      modelResults[sp.key] = neighbors;

      return `
        <div class="card">
          <div class="card-header">
            <h3><span class="model-head-dot ${sp.dot}"></span> ${sp.label}</h3>
            <span class="mono-badge">${inVocab ? "In-Vocab" : "Subword"}</span>
          </div>
          ${neighbors.map((n, i) => `
            <div class="neighbor-row">
              <div class="neighbor-top">
                <span>#${i + 1} <strong>${escapeHtml(n.word)}</strong> <small style="color:#6c6894">(${n.category})</small></span>
                <span>${n.score.toFixed(3)}</span>
              </div>
              <div class="bar-track"><div class="${sp.bar}" style="width:${Math.max(8, Math.round(n.score * 100))}%"></div></div>
            </div>
          `).join("")}
        </div>
      `;
    }).join("");

    // Chart.js comparison of top-1..K similarity scores
    const ctx = document.getElementById("nnBarChart").getContext("2d");
    if (nnChart) nnChart.destroy();
    if (typeof Chart !== "undefined") {
      const labels = Array.from({ length: topK }, (_, i) => `Rank #${i + 1}`);
      nnChart = new Chart(ctx, {
        type: "bar",
        data: {
          labels,
          datasets: [
            { label: "Word2Vec", data: labels.map((_, i) => +(modelResults.word2vec[i]?.score || 0).toFixed(3)), backgroundColor: "#10b981", borderRadius: 5 },
            { label: "GloVe", data: labels.map((_, i) => +(modelResults.glove[i]?.score || 0).toFixed(3)), backgroundColor: "#f59e0b", borderRadius: 5 },
            { label: "FastText", data: labels.map((_, i) => +(modelResults.fasttext[i]?.score || 0).toFixed(3)), backgroundColor: "#c084fc", borderRadius: 5 }
          ]
        },
        options: {
          responsive: true,
          plugins: { legend: { labels: { color: "#e2e8f0" } } },
          scales: {
            x: { ticks: { color: "#9e9ac4" }, grid: { color: "rgba(148,163,184,0.08)" } },
            y: { min: 0, max: 1, ticks: { color: "#9e9ac4" }, grid: { color: "rgba(148,163,184,0.08)" } }
          }
        }
      });
    }
  }

  // ==================== 2. ANALOGIES LAB ====================
  function runAnalogySolver() {
    const a = document.getElementById("anA").value.trim().toLowerCase();
    const b = document.getElementById("anB").value.trim().toLowerCase();
    const c = document.getElementById("anC").value.trim().toLowerCase();
    const modelKey = document.getElementById("anModelSelect").value;
    const box = document.getElementById("analogyResultsBox");

    if (!MODELS[modelKey][a] || !MODELS[modelKey][b] || !MODELS[modelKey][c]) {
      const missing = [a, b, c].filter((w) => !MODELS[modelKey][w]);
      box.innerHTML = `<div class="oov-fail">Vocabulary missing: <strong>${escapeHtml(missing.join(", "))}</strong>. Try quick presets or words like king, man, woman, paris, france, japan, dog, puppy, cat.</div>`;
      return;
    }

    const va = MODELS[modelKey][a];
    const vb = MODELS[modelKey][b];
    const vc = MODELS[modelKey][c];
    const target = new Float32Array(DIM);
    for (let d = 0; d < DIM; d++) target[d] = va[d] - vb[d] + vc[d];
    const normTarget = normalizeVec(target);

    const results = findNearest(modelKey, normTarget, 5, [a, b, c]);
    const best = results[0];

    box.innerHTML = `
      <div class="oov-ok">
        <strong>${escapeHtml(a)} − ${escapeHtml(b)} + ${escapeHtml(c)} ≈ <span style="color:#34d399;font-size:1.05rem">${escapeHtml(best.word)}</span></strong>
        <span style="margin-left:8px;font-family:var(--mono)">(cos = ${best.score.toFixed(3)})</span>
      </div>
      ${results.map((r, i) => `
        <div class="neighbor-row">
          <div class="neighbor-top">
            <span>#${i + 1} <strong>${escapeHtml(r.word)}</strong></span>
            <span>${r.score.toFixed(3)}</span>
          </div>
          <div class="bar-track"><div class="bar-fill-fasttext" style="width:${Math.max(8, Math.round(r.score * 100))}%"></div></div>
        </div>
      `).join("")}
    `;

    drawAnalogyDiagram(modelKey, a, b, c, best.word);
  }

  function drawAnalogyDiagram(modelKey, a, b, c, ans) {
    const canvas = document.getElementById("analogyCanvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const pts = projectModel2D(modelKey);
    const findPt = (word) => pts.find((p) => p.word === word) || { x: 0, y: 0, word };
    const focus = [findPt(b), findPt(a), findPt(c), findPt(ans)];

    const pad = 58;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    focus.forEach((p) => {
      minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
      minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
    });
    const sx = (maxX - minX) || 1;
    const sy = (maxY - minY) || 1;
    const toCanvas = (p) => ({
      word: p.word,
      cx: pad + ((p.x - minX) / sx) * (w - pad * 2),
      cy: h - pad - ((p.y - minY) / sy) * (h - pad * 2)
    });

    const pB = toCanvas(focus[0]);
    const pA = toCanvas(focus[1]);
    const pC = toCanvas(focus[2]);
    const pAns = toCanvas(focus[3]);

    function drawLink(from, to, color, dashed) {
      ctx.beginPath();
      if (dashed) ctx.setLineDash([5, 4]);
      ctx.moveTo(from.cx, from.cy);
      ctx.lineTo(to.cx, to.cy);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.4;
      ctx.stroke();
      ctx.setLineDash([]);
    }

    drawLink(pB, pA, "#38bdf8", false);
    drawLink(pC, pAns, "#34d399", false);
    drawLink(pB, pC, "#a855f7", true);
    drawLink(pA, pAns, "#a855f7", true);

    [
      { pt: pB, color: "#f87171", tag: `− ${b}` },
      { pt: pA, color: "#38bdf8", tag: `+ ${a}` },
      { pt: pC, color: "#c084fc", tag: `+ ${c}` },
      { pt: pAns, color: "#34d399", tag: `≈ ${ans}` }
    ].forEach(({ pt, color, tag }) => {
      ctx.beginPath();
      ctx.arc(pt.cx, pt.cy, 8, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.font = "700 13px JetBrains Mono, monospace";
      ctx.fillStyle = "#ffffff";
      ctx.fillText(tag, pt.cx + 12, pt.cy + 4);
    });

    document.getElementById("analogyCaption").textContent =
      `Offset (${b} → ${a}) transfers cleanly onto (${c} → ${ans}) in 2D PCA space.`;
  }

  // ==================== 3. OOV & TYPO TESTER ====================
  function runOovTest() {
    const raw = document.getElementById("oovInput").value.trim().toLowerCase();
    if (!raw) return;

    const inVocab = VOCAB.includes(raw);
    const ftRes = getFastTextVector(raw);
    const ftNeighbors = findNearest("fasttext", ftRes.vec, 5, inVocab ? [raw] : []);

    const matchedGrams = new Set();
    ftRes.matchedWords.forEach((m) => VOCAB_NGRAMS[m.word].forEach((g) => matchedGrams.add(g)));

    document.getElementById("oovNgramCountBadge").textContent = `${ftRes.ngrams.length} character n-grams`;
    document.getElementById("oovNgramChips").innerHTML = ftRes.ngrams.map((g) => `
      <span class="ngram-chip ${matchedGrams.has(g) ? "matched" : ""}">${escapeHtml(g)}</span>
    `).join("");

    document.getElementById("oovResultCards").innerHTML = `
      <div class="card">
        <div class="card-header"><h3><span class="model-head-dot dot-w2v"></span> Word2Vec</h3></div>
        ${inVocab
          ? `<div class="oov-ok">In vocabulary! Top match: <strong>${escapeHtml(findNearest("word2vec", MODELS.word2vec[raw], 1, [raw])[0].word)}</strong></div>`
          : `<div class="oov-fail"><strong>FAILED (OOV)</strong><br/>Whole-word lookup misses "${escapeHtml(raw)}". Cannot generate vector.</div>`
        }
      </div>
      <div class="card">
        <div class="card-header"><h3><span class="model-head-dot dot-glove"></span> GloVe</h3></div>
        ${inVocab
          ? `<div class="oov-ok">In vocabulary! Top match: <strong>${escapeHtml(findNearest("glove", MODELS.glove[raw], 1, [raw])[0].word)}</strong></div>`
          : `<div class="oov-fail"><strong>FAILED (OOV)</strong><br/>Co-occurrence matrix has no row for unseen token "${escapeHtml(raw)}".</div>`
        }
      </div>
      <div class="card">
        <div class="card-header"><h3><span class="model-head-dot dot-fasttext"></span> FastText</h3></div>
        <div class="oov-ok">
          <strong>${inVocab ? "In-Vocab + Subword" : "RECOVERED via Subwords!"}</strong><br/>
          Matched anchors: ${ftRes.matchedWords.map((m) => escapeHtml(m.word)).join(", ") || "n-gram hash"}
        </div>
        ${ftNeighbors.slice(0, 4).map((n, i) => `
          <div class="neighbor-row">
            <div class="neighbor-top"><span>#${i + 1} <strong>${escapeHtml(n.word)}</strong></span><span>${n.score.toFixed(3)}</span></div>
            <div class="bar-track"><div class="bar-fill-fasttext" style="width:${Math.max(8, Math.round(n.score * 100))}%"></div></div>
          </div>
        `).join("")}
      </div>
    `;
  }

  // ==================== 4. 2D PCA PROJECTOR ====================
  let activeCategories = new Set(Object.keys(CATEGORY_GROUPS));
  let pcaScreenPoints = [];
  let selectedPcaWord = "king";

  function renderPcaFilters() {
    document.getElementById("pcaCategoryFilters").innerHTML = Object.keys(CATEGORY_GROUPS).map((cat) => `
      <button class="chip active-chip" data-pca-cat="${cat}" type="button" style="border-color:${CATEGORY_COLORS[cat]}">${cat}</button>
    `).join("");

    document.querySelectorAll("[data-pca-cat]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cat = btn.dataset.pcaCat;
        if (activeCategories.has(cat)) {
          if (activeCategories.size > 1) activeCategories.delete(cat);
        } else {
          activeCategories.add(cat);
        }
        btn.classList.toggle("active-chip", activeCategories.has(cat));
        drawPcaScatter();
      });
    });
  }

  function drawPcaScatter() {
    const modelKey = document.getElementById("pcaModelSelect").value;
    const pts = projectModel2D(modelKey).filter((p) => activeCategories.has(p.category));
    const canvas = document.getElementById("pcaCanvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const pad = 44;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    pts.forEach((p) => {
      minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
      minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
    });
    const sx = (maxX - minX) || 1;
    const sy = (maxY - minY) || 1;

    ctx.strokeStyle = "rgba(148,163,184,0.1)";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g++) {
      const gx = pad + ((w - pad * 2) * g) / 4;
      const gy = pad + ((h - pad * 2) * g) / 4;
      ctx.beginPath(); ctx.moveTo(gx, pad); ctx.lineTo(gx, h - pad); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(pad, gy); ctx.lineTo(w - pad, gy); ctx.stroke();
    }

    pcaScreenPoints = pts.map((p) => ({
      ...p,
      cx: pad + ((p.x - minX) / sx) * (w - pad * 2),
      cy: h - pad - ((p.y - minY) / sy) * (h - pad * 2)
    }));

    pcaScreenPoints.forEach((p) => {
      const isSel = p.word === selectedPcaWord;
      const col = CATEGORY_COLORS[p.category] || "#94a3b8";
      ctx.beginPath();
      ctx.arc(p.cx, p.cy, isSel ? 9 : 5, 0, Math.PI * 2);
      ctx.fillStyle = col;
      ctx.fill();
      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      ctx.font = isSel ? "700 12px JetBrains Mono, monospace" : "500 10.5px Inter, sans-serif";
      ctx.fillStyle = isSel ? "#ffffff" : "#cbd5e1";
      ctx.fillText(p.word, p.cx + 8, p.cy + 3);
    });

    inspectPcaWord(selectedPcaWord, modelKey);
  }

  function inspectPcaWord(word, modelKey) {
    if (!MODELS[modelKey][word]) return;
    selectedPcaWord = word;
    const neighbors = findNearest(modelKey, MODELS[modelKey][word], 5, [word]);
    const cat = getCategory(word);
    document.getElementById("pcaWordDetail").innerHTML = `
      <div style="margin-bottom:10px">
        <span class="mono-badge">${escapeHtml(cat)}</span>
        <h4 style="font-size:1.15rem;margin-top:8px">"${escapeHtml(word)}"</h4>
        <div class="muted" style="margin-top:3px">Model: ${modelKey.toUpperCase()} · 32-D unit vector</div>
      </div>
      <div style="font-size:0.78rem;color:var(--text-muted);margin-bottom:6px">Top-5 Semantic Neighbors:</div>
      ${neighbors.map((n, i) => `
        <div class="neighbor-row">
          <div class="neighbor-top"><span>#${i + 1} <strong>${escapeHtml(n.word)}</strong></span><span>${n.score.toFixed(3)}</span></div>
          <div class="bar-track"><div class="bar-fill-fasttext" style="width:${Math.max(8, Math.round(n.score * 100))}%"></div></div>
        </div>
      `).join("")}
    `;
  }

  // ==================== 5. GLOVE CO-OCCURRENCE EXPLORER ====================
  let coGroup = "royalty";
  let coMeta = null;

  const CO_GROUPS = {
    royalty: ["king", "queen", "prince", "princess", "royal", "kingdom", "emperor", "empress"],
    tech: ["python", "javascript", "programming", "language", "machine", "learning", "neural", "networks"],
    medical: ["doctor", "nurse", "surgeon", "patients", "hospital", "clinic", "medicine", "treatment"],
    capitals: ["paris", "france", "london", "england", "tokyo", "japan", "rome", "italy"]
  };

  function drawCooccurrenceHeatmap() {
    const win = parseInt(document.getElementById("coWindowSlider").value, 10) || 3;
    const useLog = document.getElementById("coLogToggle").checked;
    document.getElementById("coWindowVal").textContent = win;

    const words = CO_GROUPS[coGroup];
    const mat = computeCooccurrence(win);
    const grid = words.map((w1) => words.map((w2) => {
      const raw = (mat[w1] && mat[w1][w2]) ? mat[w1][w2] : 0;
      return useLog ? Math.log1p(raw) : raw;
    }));

    const canvas = document.getElementById("cooccurCanvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const n = words.length;
    const padL = 96, padT = 68, padR = 20, padB = 20;
    const cell = Math.min((w - padL - padR) / n, (h - padT - padB) / n);

    let maxVal = 0.01;
    grid.forEach((r) => r.forEach((v) => { if (v > maxVal) maxVal = v; }));

    coMeta = { padL, padT, cell, n, words, grid, useLog };

    ctx.font = "600 11px JetBrains Mono, monospace";
    for (let i = 0; i < n; i++) {
      ctx.save();
      ctx.translate(padL + i * cell + cell / 2, padT - 10);
      ctx.rotate(-Math.PI / 5);
      ctx.fillStyle = "#cbd5e1";
      ctx.textAlign = "left";
      ctx.fillText(words[i], 0, 0);
      ctx.restore();

      ctx.fillStyle = "#cbd5e1";
      ctx.textAlign = "right";
      ctx.fillText(words[i], padL - 10, padT + i * cell + cell / 2 + 4);

      for (let j = 0; j < n; j++) {
        const val = grid[i][j];
        const t = val / maxVal;
        const r = Math.round(28 + t * 145);
        const g = Math.round(24 + t * 65);
        const b = Math.round(62 + t * 180);

        const x = padL + j * cell;
        const y = padT + i * cell;
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(x + 1.5, y + 1.5, cell - 3, cell - 3);

        ctx.fillStyle = t > 0.45 ? "#ffffff" : "#94a3b8";
        ctx.textAlign = "center";
        ctx.fillText(val.toFixed(1), x + cell / 2, y + cell / 2 + 4);
      }
    }
  }

  // ==================== 6. LEARNING QUIZ ====================
  const QUIZ_QUESTIONS = [
    {
      q: "1. Which model can generate meaningful embeddings for an unseen typo like 'quenn' or 'kingly'?",
      opts: ["Word2Vec only", "GloVe only", "FastText (via subword character n-grams)"],
      ans: 2,
      why: "FastText sums vectors of character n-grams (<qu, que, uen...), allowing generalization to unseen spellings and inflections."
    },
    {
      q: "2. How does GloVe differ conceptually from Word2Vec?",
      opts: [
        "GloVe factorizes a global word-word co-occurrence count matrix rather than scanning local windows one pair at a time",
        "GloVe uses bidirectional Transformer self-attention",
        "GloVe cannot compute word analogies"
      ],
      ans: 0,
      why: "GloVe combines global corpus co-occurrence statistics with log-bilinear factorization: w_i^T w_j ≈ log(X_ij)."
    },
    {
      q: "3. What does the classic vector operation vec('king') − vec('man') + vec('woman') illustrate?",
      opts: [
        "Linear relational structure (gender & royalty offsets behave as vector translations)",
        "That Word2Vec ignores cosine similarity",
        "That embeddings require 1-hot encoding"
      ],
      ans: 0,
      why: "Semantic relationships like gender or country→capital form consistent directional offsets in well-trained embedding spaces."
    },
    {
      q: "4. What is a major limitation shared by Word2Vec, GloVe, and FastText?",
      opts: [
        "They assign only one static vector per word type, failing to disambiguate polysemy ('bank' of river vs finance)",
        "They cannot run on CPUs",
        "They require exact character-for-character matching in all cases"
      ],
      ans: 0,
      why: "Static embeddings merge all senses of a word into a single vector; contextual models (ELMo, BERT) generate sentence-dependent vectors."
    },
    {
      q: "5. In Word2Vec, why is Skip-Gram often preferred over CBOW for rare words?",
      opts: [
        "Skip-Gram predicts multiple surrounding context words from each center word occurrence",
        "CBOW cannot handle vocabulary larger than 100 words",
        "Skip-Gram uses character n-grams"
      ],
      ans: 0,
      why: "CBOW averages the context into one prediction, smoothing out rare signals, whereas Skip-Gram treats each (center, context) pair individually."
    }
  ];

  function renderQuiz() {
    document.getElementById("quizContainer").innerHTML = QUIZ_QUESTIONS.map((item, idx) => `
      <div class="quiz-q">
        <p>${escapeHtml(item.q)}</p>
        <div class="quiz-opts">
          ${item.opts.map((o, oi) => `
            <label class="quiz-opt">
              <input type="radio" name="wq${idx}" value="${oi}" />
              <span>${escapeHtml(o)}</span>
            </label>
          `).join("")}
        </div>
        <div class="quiz-feedback" id="wq-fb-${idx}"></div>
      </div>
    `).join("");
  }

  function gradeQuiz() {
    let score = 0;
    QUIZ_QUESTIONS.forEach((item, idx) => {
      const checked = document.querySelector(`input[name="wq${idx}"]:checked`);
      const fb = document.getElementById(`wq-fb-${idx}`);
      if (!checked) {
        fb.className = "quiz-feedback bad";
        fb.textContent = "Please choose an answer.";
        return;
      }
      if (parseInt(checked.value, 10) === item.ans) {
        score++;
        fb.className = "quiz-feedback ok";
        fb.textContent = `Correct! ${item.why}`;
      } else {
        fb.className = "quiz-feedback bad";
        fb.textContent = `Not quite. ${item.why}`;
      }
    });
    document.getElementById("quizScoreBadge").textContent = `Score: ${score} / ${QUIZ_QUESTIONS.length}`;
  }

  function escapeHtml(str) {
    return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function init() {
    setupNavigation();
    renderPcaFilters();
    renderQuiz();

    // Module 1 wiring
    document.querySelectorAll("[data-nn-word]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.getElementById("nnInput").value = btn.dataset.nnWord;
        runNeighborsQuery();
      });
    });
    document.getElementById("btnRunNN").addEventListener("click", runNeighborsQuery);
    document.getElementById("nnTopK").addEventListener("change", runNeighborsQuery);
    document.getElementById("nnInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") runNeighborsQuery();
    });

    // Module 2 wiring
    document.querySelectorAll("[data-analogy]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const [a, b, c] = btn.dataset.analogy.split(",");
        document.getElementById("anA").value = a;
        document.getElementById("anB").value = b;
        document.getElementById("anC").value = c;
        runAnalogySolver();
      });
    });
    document.getElementById("btnRunAnalogy").addEventListener("click", runAnalogySolver);
    document.getElementById("anModelSelect").addEventListener("change", runAnalogySolver);

    // Module 3 wiring
    document.querySelectorAll("[data-oov]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.getElementById("oovInput").value = btn.dataset.oov;
        runOovTest();
      });
    });
    document.getElementById("btnRunOov").addEventListener("click", runOovTest);
    document.getElementById("oovInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") runOovTest();
    });

    // Module 4 wiring
    document.getElementById("pcaModelSelect").addEventListener("change", drawPcaScatter);
    const pcaCanvas = document.getElementById("pcaCanvas");
    function handlePcaPointer(e, isClick) {
      const rect = pcaCanvas.getBoundingClientRect();
      const x = (e.clientX - rect.left) * (pcaCanvas.width / rect.width);
      const y = (e.clientY - rect.top) * (pcaCanvas.height / rect.height);
      let best = null, bestDist = 20;
      for (const p of pcaScreenPoints) {
        const d = Math.hypot(p.cx - x, p.cy - y);
        if (d < bestDist) { bestDist = d; best = p; }
      }
      if (best) {
        document.getElementById("pcaHoverInfo").textContent =
          `Word: "${best.word}" · Cluster: ${best.category} · 2D PCA=(${best.x.toFixed(2)}, ${best.y.toFixed(2)})`;
        if (isClick) {
          selectedPcaWord = best.word;
          drawPcaScatter();
        }
      }
    }
    pcaCanvas.addEventListener("mousemove", (e) => handlePcaPointer(e, false));
    pcaCanvas.addEventListener("click", (e) => handlePcaPointer(e, true));

    // Module 5 wiring
    document.querySelectorAll("[data-co-group]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-co-group]").forEach((b) => b.classList.remove("active-chip"));
        btn.classList.add("active-chip");
        coGroup = btn.dataset.coGroup;
        drawCooccurrenceHeatmap();
      });
    });
    document.getElementById("coWindowSlider").addEventListener("input", drawCooccurrenceHeatmap);
    document.getElementById("coLogToggle").addEventListener("change", drawCooccurrenceHeatmap);
    document.getElementById("cooccurCanvas").addEventListener("mousemove", (e) => {
      if (!coMeta) return;
      const rect = e.target.getBoundingClientRect();
      const x = (e.clientX - rect.left) * (e.target.width / rect.width);
      const y = (e.clientY - rect.top) * (e.target.height / rect.height);
      const col = Math.floor((x - coMeta.padL) / coMeta.cell);
      const row = Math.floor((y - coMeta.padT) / coMeta.cell);
      if (row >= 0 && row < coMeta.n && col >= 0 && col < coMeta.n) {
        const val = coMeta.grid[row][col];
        document.getElementById("cooccurTooltip").textContent =
          `Pair ("${coMeta.words[row]}", "${coMeta.words[col]}"): ${coMeta.useLog ? "log(1 + X_ij)" : "Weighted Co-occurrence"} = ${val.toFixed(3)}`;
      }
    });

    // Module 6 wiring
    document.getElementById("btnCheckQuiz").addEventListener("click", gradeQuiz);
    document.getElementById("btnResetQuiz").addEventListener("click", () => {
      renderQuiz();
      document.getElementById("quizScoreBadge").textContent = `Score: 0 / ${QUIZ_QUESTIONS.length}`;
    });

    // Initial renders
    runNeighborsQuery();
    runAnalogySolver();
    runOovTest();
    drawPcaScatter();
    drawCooccurrenceHeatmap();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
