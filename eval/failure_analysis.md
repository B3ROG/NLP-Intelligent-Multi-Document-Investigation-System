# Failure analysis (auto-generated counts and examples)

## Retrieval failures (strategy = auto)

20 of 46 answerable queries do not have ALL evidence hops in the top 10.

- complete miss (no relevant chunk in top 10): 12
- partial coverage (some hop found, another missing): 8

By query type: comparison=8, numeric_natural=3, semantic=3, temporal=3, multihop=2, contradiction=1

Complete misses:
- [comparison/test] Which company reported higher cash and cash equivalents as of December 31, 2025: Amazon or Microsoft?  (router: natural-language question -> semantic-heavy)
- [contradiction/test] Is Microsoft's gross profit for the three months ended December 31, 2025 the same as for the six months ended December 3  (router: natural-language question -> semantic-heavy)
- [multihop/dev] How did Meta's reported capital expenditures in its latest 10-K compare with its latest 10-Q?  (router: mixed signals -> balanced)
- [numeric_natural/test] What was Amazon's operating income for the six months ended June 30, 2024?  (router: natural-language question -> semantic-heavy)
- [numeric_natural/test] What was Amazon's revenue for the three months ended June 30, 2024?  (router: natural-language question -> semantic-heavy)
- [numeric_natural/test] What was Tesla's gross profit for the three months ended September 30, 2025?  (router: natural-language question -> semantic-heavy)
- [semantic/test] How does Meta describe the main drivers of its capital expenditures?  (router: natural-language question -> semantic-heavy)
- [semantic/dev] What does Microsoft say about the growth drivers of its cloud business in its latest 10-K?  (router: mixed signals -> balanced)

Partial coverage:
- [comparison/test] Compare how Apple and Microsoft describe risks from supply chain or supplier concentration.  (first relevant rank 4)
- [comparison/dev] How do Amazon and Microsoft each describe competition in cloud computing?  (first relevant rank 2)
- [comparison/test] Which company reported higher cash and cash equivalents as of March 31, 2026: Amazon or Meta?  (first relevant rank 2)
- [comparison/dev] Which company reported higher operating income for the nine months ended September 30, 2025: Meta or Tesla?  (first relevant rank 1)
- [comparison/test] Which company reported higher operating income for the six months ended June 30, 2024: Meta or Tesla?  (first relevant rank 1)
- [comparison/dev] Which company reported higher revenue for the six months ended June 30, 2026: Amazon or Meta?  (first relevant rank 5)
- [comparison/test] Which company reported higher revenue for the three months ended September 30, 2026: Meta or Tesla?  (first relevant rank 8)
- [multihop/test] Did NVIDIA's latest 10-Q report higher research and development expense than its previous 10-Q?  (first relevant rank 6)

## Pipeline failures

**full**: 0/35 answerable queries not answered correctly (0 abstentions, 0 wrong answers)

  by type: 

**single**: 24/35 answerable queries not answered correctly (24 abstentions, 0 wrong answers)

  by type: temporal=8, numeric_natural=7, comparison=6, contradiction=3

- [comparison] Which company reported higher cash and cash equivalents as of December 31, 2025: Amazon or Microsoft? -> ABSTAIN | gold Amazon ($86,810 million vs $24,296 million) | no verified evidence for: Amazon cash and cash equivalents as of December 31, 2025; no ver
- [comparison] Which company reported higher cash and cash equivalents as of March 31, 2026: Amazon or Meta? -> ABSTAIN | gold Amazon ($101,816 million vs $23,426 million) | no verified evidence for: Amazon cash and cash equivalents as of March 31, 2026
- [comparison] Which company reported higher operating income for the nine months ended September 30, 2025: Meta or Tesla? -> ABSTAIN | gold Meta ($58,531 million vs $2,946 million) | no verified evidence for: Tesla operating income for the nine months ended September 30, 2
- [comparison] Which company reported higher operating income for the six months ended June 30, 2024: Meta or Tesla? -> ABSTAIN | gold Meta ($28,665 million vs $2,776 million) | no verified evidence for: Tesla operating income for the six months ended June 30, 2024
- [comparison] Which company reported higher revenue for the six months ended June 30, 2026: Amazon or Meta? -> ABSTAIN | gold Amazon ($382,125 million vs $117,111 million) | no verified evidence for: Amazon revenue for the six months ended June 30, 2026; no verifi

Unanswerable queries: 8/8 correctly abstained.
Re-retrieval rounds on answerable queries (full): mean 1.54

## NLI errors on the human-verified real-text set

Gold distribution: {'contradiction': 11, 'neutral': 86, 'entailment': 11}

**feature-LR**: neutral -> entailment: 0 (of which hypothesis names a DIFFERENT company than the premise: 0); neutral -> contradiction: 0 (different company: 0)
**zero-shot NLI**: neutral -> entailment: 31 (of which hypothesis names a DIFFERENT company than the premise: 9); neutral -> contradiction: 34 (different company: 18)
**fine-tuned NLI**: neutral -> entailment: 28 (of which hypothesis names a DIFFERENT company than the premise: 5); neutral -> contradiction: 15 (different company: 1)

Heuristic cause of the 28 false entailments of fine-tuned NLI (regex-based: VERIFY by reading):
- amount is a CHANGE (increase/decrease/up/down), not a level: 19
- different company: 5
- other (segment, scope or period - read manually): 4

Examples of false entailment (fine-tuned NLI):
- premise: [Microsoft, 10-K] Revenue increased $36.6 billion or 15% with growth across each of our segments. | hypothesis: Microsoft reported revenue of $36.6 billion.
- premise: [NVIDIA, 10-Q] Edge Computing revenue for the first quarter was $6.4 billion, up 29% from a year ago and up 10% sequentially. | hypothesis: NVIDIA reported revenue of $6.4 billion.
- premise: [NVIDIA, 10-K] Revenue for fiscal year 2026 was $215.9 billion, up 65% from a year ago. | hypothesis: Meta reported revenue of $215.9 billion.
- premise: [Microsoft, press_release] Gross margin increased $18.7 billion or 13% driven by growth in Azure and Microsoft 365 commercial clou | hypothesis: Microsoft reported gross margin of $18.7 billion.
- premise: [Tesla, 10-Q] Services and other revenue increased $2.64 billion, or 46%, in the six months ended June 30, 2026 as compared to the | hypothesis: Tesla reported revenue of $2.64 billion.
- premise: [Amazon, press_release] AWS net sales increased 39.3%—its fastest growth in nearly five years—to a $184 billion annualized revenue | hypothesis: Amazon reported net sales of $184 billion.