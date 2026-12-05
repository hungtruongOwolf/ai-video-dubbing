---
name: publish-check
description: Check a video before posting it - upload it to the owner's secondary accounts (YouTube, Facebook, Instagram, TikTok) in their own browser with Claude in Chrome, read each platform's own copyright check, and record the results in the checklist (dub check, the library page's Check panel). Use when the owner asks to check a video, a folder, or "the copyright" before dubbing or posting.
---

# Checks before posting

The owner's plan: run each platform's own check on **secondary accounts**; only a video that
is ok everywhere gets dubbed and posted on the main channel. The checklist is
`configs/publish_checks.yaml` (rules with their official page and date); the record is
`dub-workspace/checks.json`; the library page (`uv run dub ui`) shows it per video.

1. **What is missing**: `uv run dub check "VIDEO"` prints the verdict and the platform checks
   still to record. The verdict rests on the platforms' own checks only. The questions (whose
   voices, footage, music, promotion, TikTok account type, YouTube long or Shorts) are
   optional: the owner prefers to let the platforms judge, so do not ask them; record one
   (`--answer key=value`) only when the owner gives it, never a guess.
2. **The browser**: Claude in Chrome (load its tools in one ToolSearch call, then
   `tabs_context_mcp`, then a new tab). The owner signs in to the secondary accounts; never
   type a password or a code. Which file: the original before dubbing (`--file orig`), the
   dub when asked (`--file dub`). Upload with the extension's file upload tool.
3. **Per platform** (the pages change: read what the screen says, do not assume a layout):
   - **YouTube**: studio.youtube.com, Create, Upload videos. Visibility **Private**. Wait on
     the Checks step until it says done (about 3 minutes for copyright; ad suitability only
     on a monetized channel). Read: no issues, or a claim and its effect (monetized by the
     claimant, blocked in some countries, blocked worldwide). Leave it private.
     `--set youtube.copyright=clean|claim_monetized|claim_blocked_some|claim_blocked_all`
     (`--set youtube.ads=clean|limited` when shown).
   - **Facebook**: Meta Business Suite, Create reel (on the secondary Page). Its copyright
     check runs before posting. `--set facebook.copyright=clean|match`. Do not post.
   - **TikTok**: tiktok.com/tiktokstudio/upload. Turn on the copyright (music) check and the
     content check if shown; read them. `--set tiktok.music=clean|issue`,
     `--set tiktok.fyf=clean|not_eligible`. Keep it a draft (or "Only me" if the owner says).
   - **Instagram**: the app has no check before posting. Ask the owner before posting on the
     secondary account (even private); then read what happens (a notice, muted audio,
     removal). `--set instagram.copyright=clean|match|muted|removed`.
4. **Record what the screen said**, with its words and the account:
   `uv run dub check "VIDEO" --set youtube.copyright=clean --file orig --account "<secondary
   account name>" --evidence "<the platform's words>"`. Then `uv run dub check "VIDEO"` and
   tell the owner the verdict and anything to fix or to turn on when posting.

Rules:
- Upload only private, draft or "Only me" unless the owner says otherwise for that video;
  publishing, even on a secondary account, waits for their yes. Never touch the main account.
- Record only what the platform showed; a platform that showed nothing is not "clean".
- The platforms call their checks preliminary: a clean result means "no match found in their
  catalogue on that day", not a promise. Say so once in the report, not as an argument.
- No captcha solving, no password entry; if a platform asks, stop and hand it to the owner.
