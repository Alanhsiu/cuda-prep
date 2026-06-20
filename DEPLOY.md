# Deploy

Status of the GitHub Pages deployment for this site.

## Summary

| Item                | Value                                                        |
| ------------------- | ----------------------------------------------------------- |
| Repo URL (intended) | https://github.com/Alanhsiu/cuda-prep                       |
| Live URL (intended) | https://alanhsiu.github.io/cuda-prep/                       |
| Hosting             | GitHub Pages, source = **GitHub Actions** (no branch build) |
| Workflow            | `.github/workflows/deploy.yml` (official `withastro/action`)|
| `astro.config.mjs`  | `site: 'https://alanhsiu.github.io'`, `base: '/cuda-prep'`  |

## What is already done (by the agent, locally)

- ✅ All pricing and quantity claims removed (`$49`, `lifetime`, `50+`, "paid",
  preview-count language). The product page now describes a **free, growing**
  problem bank ("Full bank coming soon"). DRAFT / "NEEDS EXPERT REVIEW" banners
  left untouched (still on all 15 technical pages).
- ✅ `astro.config.mjs` configured for the Pages **project site**.
- ✅ Official Astro Pages workflow added at `.github/workflows/deploy.yml` with
  `permissions: contents: read, pages: write, id-token: write` and the
  `actions/deploy-pages@v4` step.
- ✅ `npm run build` passes clean (19 pages, no errors); verified the built
  `dist/` contains **no** pricing and that links use the `/cuda-prep/` base.
- ✅ All changes committed to local git on branch **`main`**.
- ✅ Remote `origin` pre-added → `https://github.com/Alanhsiu/cuda-prep.git`.

## ⛔ What I could NOT do — needs YOU (auth required)

I have **no GitHub credentials** in this environment: `gh` is not logged in, there
is no `GH_TOKEN`/`GITHUB_TOKEN`, no git credential helper, and the local SSH key is
not authorized on GitHub (`Permission denied (publickey)`). So I cannot create the
repo, push, or enable Pages. Do **one** of the paths below — each is ~2 minutes.

### Path A — using the `gh` CLI (recommended, fully scriptable)

Run these from `/Users/chsieh/Desktop/cuda-prep`:

```bash
# 1. Authenticate (interactive: pick GitHub.com → HTTPS → login via browser).
gh auth login

# 2. Create the PUBLIC repo on GitHub (origin remote is already set locally).
gh repo create Alanhsiu/cuda-prep --public

# 3. Push main (gh configured git's credential helper during auth).
git push -u origin main

# 4. Enable Pages with source = GitHub Actions.
gh api --method POST repos/Alanhsiu/cuda-prep/pages -f build_type=workflow
#    If that errors, try:   gh api --method PUT repos/Alanhsiu/cuda-prep/pages -f build_type=workflow
#    If it still errors, enable manually: repo Settings → Pages → Source → "GitHub Actions".

# 5. Watch the deploy workflow.
gh run watch
#    or:  gh run list   then   gh run view --log-failed   if it fails.
```

> Note: if `gh repo create` complains that `origin` already exists, that's fine —
> the remote is intentionally pre-set; just continue to step 3 (`git push`).

### Path B — web UI + git (no `gh`)

1. Go to <https://github.com/new>. Name: **`cuda-prep`**, owner **Alanhsiu**,
   visibility **Public**. **Do NOT** add a README, .gitignore, or license
   (the repo already has content). Click **Create repository**.
2. Push (origin is already set). When prompted, username = `Alanhsiu`, password =
   a **Personal Access Token** (create at github.com → Settings → Developer
   settings → Tokens; scope `repo`):
   ```bash
   git push -u origin main
   ```
3. In the repo: **Settings → Pages → Build and deployment → Source → "GitHub
   Actions"**.
4. Open the **Actions** tab and watch the **"Deploy to GitHub Pages"** run. The
   push in step 2 should have triggered it; if not, use **Run workflow** on that
   workflow (it has `workflow_dispatch` enabled).

## After it goes green

The site will be live at:

### 👉 https://alanhsiu.github.io/cuda-prep/

Verify the nav, an article, and a problem page all load with styling (CSS/links
resolve under the `/cuda-prep/` base). First deploy can take 1–3 minutes after the
workflow finishes.

## If the workflow fails

- `gh run view --log-failed` (or the Actions UI) to read the error.
- Most likely causes & fixes:
  - **Pages not enabled / "Get Pages site failed"** → do step 4 (enable Pages,
    source = GitHub Actions), then re-run the workflow.
  - **Build error** → reproduce locally with `npm run build`; it currently passes,
    so this would indicate an environment/Node difference.
- Fix, `git commit`, `git push` → the workflow re-runs automatically on push to
  `main`.
