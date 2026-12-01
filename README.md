---
title: Word Embeddings Studio
emoji: 🧠
colorFrom: purple
colorTo: indigo
sdk: static
pinned: false
license: mit
short_description: Compare Word2Vec, GloVe & FastText embeddings in browser
---

# Word Embeddings Studio

Interactive **educational simulation** comparing **Word2Vec (Skip-Gram/CBOW)**, **GloVe (Global Co-occurrence Factorization)**, and **FastText (Subword Character N-Grams)** — running 100% client-side in your browser.

No Python backend, no Gensim server, and no external API keys required. Works offline after CDN assets are cached.

## Features

| Module | Capabilities |
|--------|--------------|
| **Tri-Model Nearest Neighbors** | Query any in-vocabulary word and compare top-K nearest neighbors side-by-side across **Word2Vec**, **GloVe**, and **FastText** with Chart.js similarity charts |
| **Vector Arithmetic & Analogies** | Solve classic analogies (`king − man + woman ≈ queen`, `paris − france + japan ≈ tokyo`, etc.) with a live 2D vector-operation diagram on Canvas |
| **OOV & Typo Stress Tester** | Test out-of-vocabulary words, typos, and inflections (`kng`, `quenn`, `kingly`, `pythons`) to see Word2Vec/GloVe fail while FastText recovers via character n-grams |
| **2D PCA Semantic Space** | Explore 7 semantic clusters (Royalty, Tech, Medical, Food, Capitals, Animals, Professions) on an interactive Canvas scatter plot with hover & click details |
| **GloVe Co-occurrence Explorer** | Inspect a real context-window co-occurrence matrix computed live from the built-in 37-sentence corpus with adjustable window size |
| **Learning Center** | Clear comparisons of CBOW vs Skip-Gram, GloVe, FastText, and polysemy limitations + interactive self-test quiz |

## Tech Stack

- **HTML5** + **CSS3** — dark purple/indigo studio theme, mobile-responsive layout
- **Vanilla JavaScript** — live corpus co-occurrence matrix, simulated 32-D Word2Vec/GloVe/FastText embeddings, character n-gram OOV recovery, and 2D PCA projection
- **Chart.js** & **HTML5 Canvas** — similarity bar charts, co-occurrence heatmaps, vector arithmetic diagrams, and 2D semantic scatter plots

## Local Preview

Open `index.html` directly in any modern browser, or serve locally:

```bash
python -m http.server 7860
```

## Honesty / Educational Note

This is a **simulated educational demo**. While the GloVe co-occurrence statistics and FastText character n-gram matching run live on the built-in 37-sentence educational corpus, the 32-D embedding spaces are compact browser simulations crafted for fast, reliable learning rather than billion-token pretrained corpora.

## License

MIT
