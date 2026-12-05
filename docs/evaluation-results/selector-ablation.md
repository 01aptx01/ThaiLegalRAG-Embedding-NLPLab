# Evidence selection and answer quality

The 40-question confirmation compares Select and Direct on 160 matched question/retriever pairs. Both conditions use the same saved retrieval rankings, answer generator and validation flow. The verdicts below concern the final displayed answer and its citations in the pinned benchmark corpus.

## Answer quality across 160 pairs

| Final outcome | Select | Direct | Direct minus Select |
|---|---:|---:|---:|
| Correct, complete and supported by the cited statutes | 73 | 92 | +19 |
| Materially misleading or unsupported | 28 | 47 | +19 |
| Partially correct | 14 | 9 | −5 |
| Abstained | 45 | 12 | −33 |

Direct gained 11.9 percentage points for supported answers (95% question bootstrap interval 3.1 to 21.3 points) and 11.9 points for misleading answers (3.8 to 20.0 points). The share of returned answers marked supported was 63.5% for Select and 62.2% for Direct. The 35 cases where only Direct answered yielded 11 supported answers, 23 misleading answers and one partial answer. Both Select-only answers were marked misleading.

Among the 58 pairs where the saved top five lacked a benchmark reference statute, misleading answers increased from 20 to 36. In the remaining 102 pairs, they increased from 8 to 11, while supported answers increased from 69 to 85. A different statute can provide valid support and should receive credit when it does.

## Limits of the quality labels

Typhoon graded the answers with the condition name hidden, using the reference and cited statutes. It is the same model used for generation. A second AI model spot-checked 20 displayed answers and agreed exactly on 11 labels. Substituting those 20 judgments still yields more supported answers for Direct (87 versus 71) and more misleading answers (49 versus 28). The spot check sampled disagreements in abstention and cases where both modes answered. Its agreement rate describes that sample. The bootstrap intervals account for repeated retrievers within a question and leave grader error and sampling bias outside the interval.

The original confirmation balanced run order overall. Select always ran first for R1 and R3, and Direct always ran first for R2 and R4. The harness now alternates the first condition across questions within each retriever, so future runs can check results by retriever with balanced order.

## Context stress test

Eight questions were drawn with a single reference statute present in a saved top five. Direct answered each question under four contexts. The same four retrieved non-reference statutes appear in the last three contexts. Order of context runs was shuffled within each question. All 32 runs completed on the first attempt, with no statutes omitted from prompts. The judgment stage for saved answers used 66 API calls and the context test with scoring used 69.

| Context | Supported | Misleading | Partial | Abstained | Median recorded input tokens |
|---|---:|---:|---:|---:|---:|
| Reference statute alone | 5 | 1 | 1 | 1 | 382 |
| Five statutes, reference first | 7 | 1 | 0 | 0 | 1,230 |
| Same five statutes, reference in the middle | 7 | 1 | 0 | 0 | 1,230 |
| Four statutes, reference removed | 2 | 4 | 0 | 2 | 1,079 |

Removing the reference still left alternative provisions that could support a scoped or partial answer in two questions. In the six questions without sufficient remaining evidence, Direct gave four materially unsupported answers and abstained twice. For example, it cited a rule about the contents of an insurance policy as support for whether a change of transport method ends coverage. The cited rule did not answer that question.

The two five-statute placements received identical per-question labels in this sample. Reading the texts also exposed scope changes that the grader accepted, including an answer about a liquidator's general powers that drew extra duties from a provision specific to public companies. The eight cases give examples of these effects. They give limited evidence about which number or position of statutes works best.

## Decision

Keep Select as the default for now. Direct increases the number of supported answers on this benchmark, alongside a comparable increase in misleading answers. The largest increase in misleading answers occurs when retrieval misses the reference statute, and the stress test confirms a failure mode when supplied evidence is insufficient. These results support reporting the tradeoff as an experiment in Evaluate if the team later chooses to publish it. A live Direct mode would benefit from independently reviewed quality scores and an improved way to abstain on weak evidence.

The [review script](../../examples/review_selector_ablation.py) provides the `review`, `context`, and `summary` commands for reproducing the quality scoring and context test.
