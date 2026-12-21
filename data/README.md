# Bundled evaluation data

Both files were written for this repository and are MIT-licensed with the code. Neither is copied
from a public benchmark.

- `qa.jsonl` - 24 four-way multiple-choice items (facts, arithmetic, review sentiment, topic
  classification). Used for task accuracy and for answer *agreement* between a variant and the
  baseline. 24 items is tiny: one item is ~4 accuracy points, so treat small deltas as noise.
- `ppl_sample.txt` - ~450 words of original English prose used for perplexity. Perplexity is
  only compared between variants of the **same** model and tokenizer.
