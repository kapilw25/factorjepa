---
description: Re-explain the most recent concept / code / decision the way you'd explain it to a curious 5-year-old — bullet lines only, at most 15 words each, zero jargon, one everyday analogy
argument-hint: [optional concept name; default = most recent technical thing discussed]
---

# /eli5 — explain like I'm 5

Target: $ARGUMENTS (if blank, take the most recent technical concept, code construct, decision, or piece of jargon from the conversation).

Owner, Thu Dec 24 2026: "update /eli5 SKILL to explain in bullet lines and max 15 words per bullet line".

## Constraints (hard)

1. **Bullet lines only.** Every line of the explanation is a `- ` bullet. No paragraphs, no prose between bullets.
2. **At most 15 words per bullet.** Count them. A longer bullet is split into two bullets, never squeezed.
3. **Zero jargon.** No domain terms unless the same bullet defines them with a non-domain analogy. "Encoder" → "the camera that takes a photo of an idea". "POC" → "a tiny test before we cook the whole meal".
4. **One concrete analogy from everyday life.** Cooking, sports, building blocks, animals, weather, school, kitchen, post office — pick the one that maps cleanest and keep it for every bullet.
5. **Eight bullets maximum.** Brevity matters more than completeness — kid attention span.
6. **Stop before nuance.** Edge cases, exceptions, caveats are NOT eli5 material. If a misunderstanding would be actively dangerous to act on, add ONE last bullet starting with "Grown-up footnote:" (also at most 15 words).

## Output structure

- **The thing** (1 bullet): "<thing> is like <analogy>."
- **How it works** (1 to 3 bullets): "When you <action>, the <analogy-element> does <behavior>."
- **Why we care** (1 to 2 bullets): "Without it, <bad outcome in everyday terms>."
- **How we know it worked** (1 to 2 bullets): "You can tell it works when <observable signal>."
- Optional last bullet: "Grown-up footnote: <single nuance>."

## Self-check before sending

- Every line starts with `- `.
- Count the words of every bullet: 15 or fewer, or split it.
- Cross out any word that needs a textbook to define. Crossed out 3+ words: rewrite.

**Distinction from sibling commands**: this is translation (complex → simple), not critique. Don't add `/brutal`-style failure lists or `/missing`-style gap enumeration. Pure pedagogy.
