# Review Needed

Everything an autonomous run shouldn't decide alone, plus every spot where CUDA
accuracy must be verified by you (the expert). Ordered by priority.

> **Global caveat:** All CUDA code and explanations were drafted by an LLM and are
> **unverified**. None of it was compiled or run (no GPU in this environment, by
> constraint). Treat every kernel as "plausible but unchecked" until you've read it.

---

## P0 — CUDA technical accuracy (verify before publishing anything)

These are the claims most likely to contain subtle errors. Check correctness AND
that the explanation matches how you'd actually say it in an interview.

- [ ] **`problems/07-prefix-sum-scan.md` — Blelloch work-efficient scan.** Up-sweep/
      down-sweep index math and `__syncthreads()` placement are notoriously easy to
      get off-by-one. Verify the kernel produces a correct exclusive scan and that
      the multi-block "block sums" note is right.
- [ ] **`problems/03-parallel-reduction.md` — reduction.** Verify: the
      `__shfl_down_sync` warp-finish, the mask `0xffffffff`, the sequential-addressing
      claim (divergence-free + bank-conflict-free), and that the final/partial-sum
      combine stage is described correctly.
- [ ] **`problems/04-matrix-transpose.md` — shared-memory transpose.** Confirm the
      `tile[32][33]` padding rationale, that BOTH reads and writes are coalesced, and
      the `__syncthreads()` between load and store.
- [ ] **`problems/10-softmax.md` — numerically-stable softmax.** Verify the
      max-then-sum two-pass logic, the `exp(x - max)` stability argument, and the
      per-row → block mapping.
- [ ] **`problems/05-tiled-matrix-multiply.md`** — tiling, the arithmetic-intensity
      argument, boundary handling for non-tile-multiple dimensions.
- [ ] **`problems/06-histogram.md`** — the shared-memory privatization claim and
      atomic-contention reasoning.
- [ ] **`problems/08-stencil-1d.md`** — halo/ghost-cell loading and boundary
      handling at array edges.
- [ ] **`problems/09-dot-product.md`** — elementwise-multiply + reduction combine.
- [ ] **`problems/01-vector-add.md`, `02-saxpy.md`** — grid-stride loop and the
      memory-bound / arithmetic-intensity framing (lower risk, still confirm).
- [ ] **`blog/01-memory-coalescing.md`** — the before/after kernel and the
      transaction-count intuition; confirm the "~2–10×" framing is acceptable.
- [ ] **`blog/02-shared-memory-bank-conflicts.md`** — 32 banks / 4-byte words,
      the `[32][33]` fix, broadcast case.
- [ ] **`blog/03-occupancy-warp-divergence.md`** — the "higher occupancy isn't
      always better / it's a means not an end" nuance; the divergence refactor example.
- [ ] **`blog/04-top-15-cuda-interview-questions.md`** — read all 15 model answers;
      these are the most quotable and most likely to be screenshotted.
- [ ] **`blog/05-profiling-nsight.md`** — nsys-vs-ncu split, metric names (achieved
      occupancy, "long scoreboard" stall, roofline), and that legacy nvprof/nvvp note.

### Hardware-constant assumptions made throughout
- [ ] Warps are **32 threads**; shared memory is **32 banks × 4 bytes**; ~128-byte
      L1 lines / 32-byte sectors. These are stated as "typical / architecture-
      dependent" but confirm they match the architecture(s) you want to target
      (and decide whether to name a specific arch, e.g. Ampere/Hopper).
- [ ] Code uses `__shfl_down_sync` with full mask `0xffffffff` (post-Volta API).
      Confirm that's the baseline you want to assume.

---

## P1 — Decisions I made for you (change if you disagree)

- [ ] **Framework versions:** Astro `^5.5` + the Astro 5 content-layer `glob()`
      loader, schema in `src/content.config.ts`. (Newer than some tutorials assume.)
- [ ] **Node installed via Homebrew** (`brew install node`, v26) since none was on
      PATH. If you use nvm/volta, you may want to pin a version (add `.nvmrc`).
- [ ] **No CSS framework.** Hand-written `global.css` custom theme to avoid looking
      like a template. If you'd rather use Tailwind, it's a swap.
- [ ] **Dark mode is the default**, light mode via `prefers-color-scheme` only
      (no manual toggle). Add a toggle if you want one.
- [ ] **Brand/identity:** name "CUDA Interview Prep", `<>` glyph logo, green accent.
      Placeholder — rename/restyle freely.
- [x] **Pricing — REMOVED.** All pricing ($49/lifetime) and quantity claims
      ("50+ problems", preview counts) were stripped in the deploy run. The
      product page now presents the bank as a free, growing collection
      ("Full bank coming soon"). Re-introduce pricing later only if you choose to.
- [ ] **Product framing:** the bank is now presented as free and growing. Decide
      later whether to monetize/gate it; if so, restore a pricing section.
- [ ] **Draft banner placement:** rendered by the page templates (not in Markdown)
      so it can't be forgotten. Removing it later = edit two `[...slug].astro` files.
- [ ] **Code fences use `cpp`** (not `cuda`) because Shiki has no reliable `cuda`
      grammar; this gives correct C/C++ highlighting for CUDA. Fine to keep.
- [ ] **Dates:** all content `pubDate: 2026-06-19` (today). Adjust per real
      publish schedule.
- [ ] **`astro.config.mjs` `site` is `https://example.com`** placeholder. Set your
      real URL (and `base` if deploying to a GitHub Pages project subpath) before deploy.

---

## P2 — Not built this run (intentional placeholders / future work)

- [ ] **Email capture is non-functional** — static form, `preventDefault`, TODO
      comment with exact Buttondown/ConvertKit wiring in `EmailCapture.astro`.
- [ ] **Checkout is non-functional** — CTA links to the email signup; TODO comment
      in `product.astro` for Gumroad/Lemon Squeezy/Stripe Payment Link.
- [ ] No analytics, sitemap, or RSS feed. (Astro has official integrations:
      `@astrojs/sitemap`, `@astrojs/rss` — easy adds, free.)
- [ ] No OG/social preview images (only text meta tags).
- [ ] No tests/CI. Consider a GitHub Action running `npm run build` on PRs.
- [ ] No `LICENSE` file — add one before making the repo public.
- [ ] The bank ships with 10 problems and no advertised count. Keep adding more;
      no marketing claim now depends on a specific number.
- [ ] Accessibility/SEO pass not done (heading order, alt text, color contrast in
      light mode all look reasonable but unaudited).

---

## Prioritized TODO — what to do next, in order

1. **Verify the P0 CUDA content**, starting with scan → reduction → transpose →
   softmax (highest error risk). Compile a couple kernels on a real GPU if you can.
2. Remove the DRAFT banner from pieces you've verified (or add a `draft: false` +
   conditional banner if you want per-file control).
3. Decide whether to monetize later (pricing was removed; the bank is free now).
4. Wire the **email provider** (Buttondown is the fastest no-backend option).
5. Site is deployed to **GitHub Pages** (see `DEPLOY.md`). `site`/`base` are set.
6. Wire **checkout** once you have a product to sell.
7. Grow the problem bank toward the advertised count; add sitemap + RSS.
