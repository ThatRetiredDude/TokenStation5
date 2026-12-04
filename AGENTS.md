# AGENTS.md — TokenStation5

> **PUBLIC repository** — PS5 (jailbroken / Linux) and Linux Vulkan AI inference appliance (`ts5` C++17/Vulkan engine + Prospero Store `PPSA99555` package).

## Commands (run from repo root)
- PS5 SDK + RADV setup (Linux): `ps5/setup.sh`
- Build PS5 title (`build/ps5/PPSA99555`): `ps5/build.sh`

## Git & PR Workflow (`feat/*` → `main`)
- **Protected `main`:** GitHub Rulesets require PRs (squash-merge, auto-delete branch) and passing `ps5-title` CI (runs on free GitHub-hosted `ubuntu-24.04` runners).
- **Branch naming:** `feat/<slug>`, `fix/<slug>`, `ci/<slug>`, `docs/<slug>`, `chore/<slug>` (never leave orphan `claude/*` or `cursor/*` branches).
- **Releases:** Trigger `.github/workflows/release.yml` by tagging `v*` or `XX.XXX.XXX` (e.g., `01.000.001`). Never use generic tags (`latest`, `nightly`)—the Prospero Store catalog rejects them.

## Hard Invariants (Always / Ask First / Never)
- **Always:** Treat every commit, log, and PR comment as **public** (open-source repo).
- **Ask first:** Modifying `.github/workflows/*`, `LICENSING.md`, `SECURITY.md`, or publishing release tags.
- **Never:**
  - Commit secrets, API keys, private LAN/Tailscale IPs, personal SSH hostnames, or private DoorbellOS/proprietary code into this public repo.
  - Attach a self-hosted runner to this public repo (untrusted PR security risk; public repos already have unlimited free GitHub Actions).
