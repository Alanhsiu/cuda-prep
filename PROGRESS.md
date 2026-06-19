# Build Progress Log

A chronological log of what this autonomous build run did, in order.

## Environment setup
1. Inspected the project directory — it was empty. No `node`/`npm` on PATH.
2. Found Homebrew available; installed Node.js via `brew install node` →
   Node `v26.3.1`, npm `11.16.0`. Git `2.39.5` already present.

## Scaffolding (hand-written, no interactive generator)
3. Created `package.json` (Astro 5, type: module, dev/build/preview scripts).
4. Created `astro.config.mjs` — `output: static`, Shiki `github-dark-dimmed`
   theme, with deploy notes for `site`/`base`.
5. Created `tsconfig.json` extending `astro/tsconfigs/strict`.
6. Created `.gitignore` (node_modules, dist, .astro, .env, .DS_Store, editors).
7. Created `src/content.config.ts` — two content collections via the Astro 5
   glob loader: `blog` and `problems`, each with a Zod schema. `draft` defaults
   to `true` (everything starts unverified).

## Custom theme & components
8. Wrote `src/styles/global.css` — a hand-built theme (NOT a template): "warp
   green" accent, deep-slate dark mode (default) + a mirrored light mode via
   `prefers-color-scheme`, readable Shiki code blocks, cards, badges, hero,
   pricing, email-capture, and full prose typography (tables, blockquotes,
   `<details>`).
9. Built components: `DraftBanner.astro` (the "NEEDS EXPERT REVIEW" banner),
   `Header.astro`, `Footer.astro`, `EmailCapture.astro` (static form with a
   TODO to wire Buttondown/ConvertKit).
10. Built `layouts/BaseLayout.astro` (head/SEO meta, inline SVG favicon, header
    + footer shell).

## Pages
11. `src/pages/index.astro` — landing page: hero value prop, "who this is for"
    (3 cards), "what you get" (4 cards), latest-articles grid, email capture.
12. `src/pages/blog/index.astro` — article index (cards, tags, dates).
13. `src/pages/blog/[...slug].astro` — article template; renders the draft
    banner automatically + an email capture at the end.
14. `src/pages/product.astro` — paid "CUDA Interview Problem Bank" page: what's
    inside, $49 launch pricing card (TODO checkout), 3 preview problems.
15. `src/pages/problem-bank/index.astro` — problem index with difficulty/topic
    badges.
16. `src/pages/problem-bank/[...slug].astro` — problem template; renders the
    draft banner automatically.

> Design decision: the draft banner lives in the page templates, not the
> Markdown, so it always appears on every article and every solution and can't
> be forgotten.

## Content (generated in parallel by subagents, to strict format specs)
17. 5 draft blog articles (`src/content/blog/`), 1200–1700 words each incl. code:
    memory coalescing · shared memory & bank conflicts · occupancy & warp
    divergence · top 15 interview questions · profiling with Nsight.
18. 10 draft problems (`src/content/problems/`), each with the same 7-section
    layout (Statement, Constraints, Hints in `<details>`, Solution Approach,
    Annotated CUDA Code, Performance Notes, Interview Follow-ups):
    vector add · SAXPY · parallel reduction · matrix transpose · tiled matmul ·
    histogram · prefix-sum/scan · 1D stencil · dot product · softmax.

## Verification
19. `npm install` succeeded (esbuild platform binary confirmed working despite
    npm 11's allow-scripts notice).
20. `npm run build` — **clean, 19 pages built**, no errors.
21. Checked output: exactly 15 draft banners in `dist/` (5 articles + 10
    problems), `<details>` hint blocks render, Shiki `cpp` code blocks render.
22. Verified every problem contains all 7 required `##` sections and a valid
    `difficulty` enum value.

## Docs
23. Wrote `README.md` (run/build/deploy-free, structure, how to add content,
    form/checkout wiring TODOs).
24. Wrote this `PROGRESS.md` and `REVIEW_NEEDED.md`.

## Git
25. Initialized a local git repo and committed in logical chunks (scaffold,
    theme/components, pages, content, docs). Nothing pushed to any remote.

---

## SUMMARY — what to look at first when you're back

**Read this order:**

1. **`REVIEW_NEEDED.md`** — the prioritized list of CUDA-accuracy items to verify
   and decisions I made on your behalf. Start here.
2. **Run it:** `npm run dev`, open http://localhost:4321, click through `/`,
   `/blog`, a couple articles, `/product`, `/problem-bank`, a couple problems.
3. **Verify the CUDA technical content** (the only thing that truly needs your
   expert eye). Highest-stakes / most error-prone pieces to scrutinize first:
   - `src/content/problems/07-prefix-sum-scan.md` (Blelloch scan — easy to get
     index/sync details subtly wrong)
   - `src/content/problems/03-parallel-reduction.md` (warp-shuffle finish,
     bank-conflict claims)
   - `src/content/problems/04-matrix-transpose.md` (the `[32][33]` padding claim)
   - `src/content/problems/10-softmax.md` (two-pass numerical-stability logic)
   - `src/content/blog/03-occupancy-warp-divergence.md` (the "100% occupancy
     isn't the goal" nuance — make sure it matches how you'd say it)
4. **The two intentional placeholders** to wire up when you're ready:
   email form (`EmailCapture.astro`) and checkout (`product.astro`).

**Status:** `npm run build` is clean. All 8 deliverables exist. Every technical
piece carries the DRAFT banner. Nothing was deployed or pushed.
