# M19 research: how else to make a 60-minute dub take ~5 minutes

The owner (2026-12-03): optimising the old pipeline step by step is not enough; look at how
others solve it, and not only dubbing companies: "this is simply a technical problem, and there
are other places we can learn from". Four research passes (dubbing products; TTS and voice
conversion; scheduling and cost; other fields) were read against our measurements
(docs/m19-speed.md). What came out, and what we do with it.

## The target

5-10 minutes for a 60-minute video, on one GPU, at no higher cost per video. Other products'
published times are not a yardstick: they do different work (no self-reference voices, no
back-check of every take, other quality bars), so being "faster than X" says nothing about
this goal. The only question is how much work can still be removed or overlapped.

At the start of this research a fresh 60-minute video took ~30 minutes; after the storage fix
(docs/m19-speed.md) the 38-minute drama takes 858 s, ~21-22 minutes for 60.

## The floor, stated plainly

- **GPU work** on one GPU: ~950 s per 60 minutes (separation, ASR, TTS, back-checks). Five
  minutes needs 3-4x less GPU work *and* everything else (LLM, CPU, I/O) hidden under it.
- **A cold pod** takes 4-12 minutes to boot (environments and weights from the volume): alone
  more than the goal. Five minutes needs a warm pod or serverless fan-out.
- Multi-GPU pods were rejected by the owner: they shorten the wall time but not the cost per
  video (cost = $/h x time, and the GPU hours stay the same or grow).

## Tier A: cheap and certain (doing now)

1. **Size thread pools from the CPU quota, not the cores in sight** (Go's automaxprocs, the
   JVM's container support, scikit-learn and Indeed's reports of 2-30x). Done (75b7239):
   throttling gone.
2. **Keep small-file I/O off the network file system**: the HPC burst buffer (write node-local,
   stage out after) and Netflix's local scratch for encodes. Done (a0d1948): the measurement
   that found it is in docs/m19-speed.md ("The network volume on the event loop").
3. **Cheapest test first** (the Viola-Jones cascade; speculative rejection): the self-reference
   check cascade is in. Next: generate candidates lazily, the next one only when the last
   failed.
4. **FlashInfer for OmniVoice**: installed; its 3.6x on TTS was hidden by (1) and (2); measured
   again with them fixed.

## Tier B: rethink the costliest part (self-reference search, ~half of the TTS calls)

5. **Make the reference another way**:
   - one reference per actor, reused across the episodes of a series (ElevenLabs' track clone);
   - a native Vietnamese sentence converted to the actor's timbre (Seed-VC, OpenVoice): the
     accent of a native speaker, the voice of the actor;
   - accent-agnostic guidance at sampling time (AAG, tried on OmniVoice itself) when its code
     is out.
   Could remove up to half of the TTS work; needs ears.
6. **G-OmniVoice** (OmniVoice fine-tuned on Vietnamese; WER 0.026 vs 0.071 reported, same
   speed): fewer failed takes, fewer retakes, maybe a better "đ". Needs `trust_remote_code`:
   only with the owner's yes.

## Tier C: change the architecture

7. **A CTC verifier instead of Whisper for the back-check** (a Vietnamese CTC model reported
   ~19x faster than PhoWhisper at similar accuracy), with a goodness-of-pronunciation score
   per syllable: Whisper's language model "hears" what should have been said (a study found
   it missed 82.7% of mispronunciations), which is the owner's "đâu" heard as "tâu".
8. **Scene chunks in a pipeline** (Netflix's encode chunks, Meta's and Ray Data's streaming
   execution): read the whole script once for the cast and glossary, then voice each scene as
   soon as it is translated. Estimated 15-45% off the wall time.
9. **Serverless fan-out** for the voicing: billed by GPU-second used, so cost-neutral when the
   pod's GPU is under ~62% busy (RTX PRO 4500: $1.15/h serverless vs $0.72/h pod). The only
   road to ~5 minutes; large work.
10. **Deliver the first minutes early** (HLS-style progressive delivery, as Mux does): the
    owner watches the start while the rest is voiced.

## Not recommended

- End-to-end speech-to-speech translation: no open model for Chinese -> Vietnamese.
- Spot/interruptible pods: no longer sold by Runpod.
- More GPUs on one pod: more cost per video (above).

## Order

Tier A first (measuring), then 5 and 7 (they remove the most GPU work), then 8, then 9 if
still needed. Open questions for the owner: G-OmniVoice's `trust_remote_code`; whether series
with the same cast are common (reusable references); whether early first minutes are wanted.
