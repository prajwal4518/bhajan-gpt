# Unicode NFC normalization and whole-Bhajan Dataset Splits

Established that Devanagari visual syllables map to multiple Unicode code points (consonants, *matras*, *halant*), that visually identical Devanagari words (such as nukta variants) can differ in raw code points until `unicodedata.normalize("NFC", text)` maps them to one canonical sequence, and that **Dataset Splits** must partition by whole **Bhajan** so no **Chorus** or **Stanza** leaks across `train` and `val`.

## Evidence

After clarifying Unicode and NFC via `/wait-what`, scored 3/3 on Lesson 01's balanced recall check covering NFC canonical equivalence, whole-**Bhajan** split isolation, and Devanagari code-point lengths.

## Implications

Ready to implement Issue #2 (Corpus Normalizer & Splitter) via `/tdd` and move on to character-level Devanagari **Tokenizer** design in Issue #4 without re-explaining Unicode code points.
