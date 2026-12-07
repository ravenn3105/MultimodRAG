# RAG evaluation: mmlongbench

2026-12-07 · 62 questions (43 with evidence to score retrieval, 16 unanswerable) · 7 documents, 473 indexed entries · searching each question's own document · top 5 sources · embeddings `embed-v4.0` · rerank `rerank-v3.5` · page images of text sources: 3

## Retrieval

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR | Evidence page image | Avg context (chars) |
|---|---|---|---|---|---|---|
| vector, standard | 60% | 81% | 88% | 0.72 | 93% | 3,238 |
| vector, hierarchical | 65% | 88% | 93% | 0.78 | 93% | 6,033 |
| vector + rerank, standard | 58% | 84% | 91% | 0.73 | 88% | 7,701 |
| vector + rerank, hierarchical | 58% | 88% | 93% | 0.74 | 88% | 9,699 |

**Hit@k**: share of questions where one of the first k sources contains the evidence (the evidence quote, or a passage or page image from an evidence page). **MRR**: mean of 1/rank of the first such source. Hierarchical mode sends whole sections, so compare hit rates together with context size.
**Evidence page image**: share of questions with evidence pages where the image of one of those pages is among the sources, so the model sees the page itself.

## Answers

| Configuration | Correct | Score | Cites the evidence | Says "not in the documents" when right | Says it when wrong | Accuracy, all questions |
|---|---|---|---|---|---|---|
| vector, standard | 39% | 0.43 | 72% | 94% | 24% | 53% |
| vector, hierarchical | 46% | 0.49 | 72% | 94% | 17% | 58% |
| vector + rerank, standard | 48% | 0.53 | 72% | 81% | 24% | 56% |
| vector + rerank, hierarchical | 41% | 0.45 | 70% | 81% | 24% | 52% |

Graded by Gemini against the reference answers (correct = 1, partial = 0.5); Correct, Score and Cites the evidence are over answerable questions. **Cites the evidence**: a source the answer cites contains the evidence.
For unanswerable questions the right answer is to say the documents don't contain it; **Says it when wrong** is the share of answerable questions where the system said that instead of answering. **Accuracy, all questions** counts both kinds.

### With and without the evidence page image

Correct answers to answerable questions, by whether an evidence page's image was among the sources.

| Configuration | Image in sources | Correct | Image not in sources | Correct |
|---|---|---|---|---|
| vector, standard | 40 | 45% | 3 | 0% |
| vector, hierarchical | 40 | 52% | 3 | 0% |
| vector + rerank, standard | 38 | 58% | 5 | 0% |
| vector + rerank, hierarchical | 38 | 47% | 5 | 0% |

## By question type

Hit@5 (retrieval) / correct answers for each configuration.

| Type | Questions | vector, standard | vector, hierarchical | vector + rerank, standard | vector + rerank, hierarchical |
|---|---|---|---|---|---|
| chart | 1 | 100% / 0% | 100% / 0% | 100% / 0% | 100% / 0% |
| figure | 21 | 89% / 29% | 95% / 38% | 84% / 24% | 89% / 14% |
| layout | 15 | 85% / 20% | 92% / 20% | 100% / 33% | 100% / 20% |
| multi-page | 14 | 100% / 14% | 100% / 14% | 100% / 21% | 100% / 21% |
| table | 6 | 100% / 17% | 100% / 33% | 100% / 67% | 100% / 50% |
| text | 22 | 95% / 59% | 95% / 64% | 95% / 73% | 95% / 68% |
| unanswerable | 16 | – / 94% | – / 94% | – / 81% | – / 81% |

## Never retrieved (0)

Every question's evidence was retrieved by at least one configuration.
