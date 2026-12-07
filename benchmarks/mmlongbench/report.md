# RAG evaluation: mmlongbench

2026-12-07 · 62 questions (43 with evidence to score retrieval, 16 unanswerable) · 7 documents, 473 indexed entries · searching each question's own document · top 5 sources · embeddings `embed-v4.0` · rerank `rerank-v3.5`

## Retrieval

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR | Avg context (chars) |
|---|---|---|---|---|---|
| vector, standard | 60% | 81% | 88% | 0.72 | 3,238 |
| vector, hierarchical | 65% | 88% | 93% | 0.78 | 6,033 |
| vector + rerank, standard | 58% | 84% | 91% | 0.73 | 7,701 |
| vector + rerank, hierarchical | 58% | 88% | 93% | 0.74 | 9,699 |

**Hit@k**: share of questions where one of the first k sources contains the evidence (the evidence quote, or a passage or page image from an evidence page). **MRR**: mean of 1/rank of the first such source. Hierarchical mode sends whole sections, so compare hit rates together with context size.

## Answers

| Configuration | Correct | Score | Cites the evidence | Says "not in the documents" when right | Says it when wrong | Accuracy, all questions |
|---|---|---|---|---|---|---|
| vector, standard | 43% | 0.48 | 72% | 94% | 35% | 56% |
| vector, hierarchical | 41% | 0.45 | 65% | 94% | 33% | 55% |
| vector + rerank, standard | 41% | 0.45 | 63% | 88% | 35% | 53% |
| vector + rerank, hierarchical | 37% | 0.40 | 65% | 94% | 35% | 52% |

Graded by Gemini against the reference answers (correct = 1, partial = 0.5); Correct, Score and Cites the evidence are over answerable questions. **Cites the evidence**: a source the answer cites contains the evidence.
For unanswerable questions the right answer is to say the documents don't contain it; **Says it when wrong** is the share of answerable questions where the system said that instead of answering. **Accuracy, all questions** counts both kinds.

## By question type

Hit@5 (retrieval) / correct answers for each configuration.

| Type | Questions | vector, standard | vector, hierarchical | vector + rerank, standard | vector + rerank, hierarchical |
|---|---|---|---|---|---|
| chart | 1 | 100% / 0% | 100% / 100% | 100% / 0% | 100% / 0% |
| figure | 21 | 89% / 29% | 95% / 24% | 84% / 24% | 89% / 14% |
| layout | 15 | 85% / 33% | 92% / 27% | 100% / 33% | 100% / 27% |
| multi-page | 14 | 100% / 21% | 100% / 21% | 100% / 14% | 100% / 14% |
| table | 6 | 100% / 33% | 100% / 17% | 100% / 33% | 100% / 33% |
| text | 22 | 95% / 55% | 95% / 50% | 95% / 59% | 95% / 55% |
| unanswerable | 16 | – / 94% | – / 94% | – / 88% | – / 94% |

## Never retrieved (0)

Every question's evidence was retrieved by at least one configuration.
