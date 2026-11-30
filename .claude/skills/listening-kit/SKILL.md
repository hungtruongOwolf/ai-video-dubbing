---
name: listening-kit
description: Build a blind listening test for the user to judge dubs by ear (accent, naturalness, likeness), then analyse the ratings they paste back. Use when measures cannot settle a question about how the dub sounds, or the user wants to compare versions by ear.
---

# A blind listening kit

Design (learned the hard way, docs/m15-review-feedback.md): a two-take "which is better" kit
measured the order the takes were heard in (the second one won 17 of 20), not the dubs. So:
each take is rated on its own 1-5 scale, the takes are in a random order per line, a few lines
hear one take twice (the listener's consistency), loudness is matched, the actor's original is
there for reference, and the answer key never sits next to the kit.

1. **The dubs to compare** are job dirs of the same video (copy the job dir before each arm).
   Their clips must be on the laptop or the pod running (`tools/clips.py`).
2. **Build**:
   ```
   uv run python tools/listening_kit.py --video "VIDEO" --job A=DIR_A --job B=DIR_B \
       --label A="what A is" --label B="what B is" --n 12 [--max-units 6 | --min-ms 1500] \
       --repeats 3 --out "KIT_DIR" --name NAME [--question "..." --scale "..."]
   ```
   Put KIT_DIR where the user keeps their videos; the key goes to dub-workspace/kits/.
   Check the page renders (each take has a player): a headless browser screenshot, e.g.
   `msedge --headless=new --screenshot=shot.png file:///.../NAME.html`.
3. **Hand it over**: the path, "rate each take on its own, then 'Xem kết quả' and paste the
   summary".
4. **Analyse** the pasted summary: mean per version; paired per line (better / same / worse
   than the reference version, and a sign test); the repeats' mean difference is the noise:
   a gap smaller than it is not a result. Compare with the automatic measures (back-check,
   DNSMOS) and say whether they agree.

Pitfalls: a version that is not the actor (a native voice as a floor) is rated on a different
footing; few lines (12) give wide intervals - say so.
