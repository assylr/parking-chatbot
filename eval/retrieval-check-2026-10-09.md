# Retrieval check — 2026-10-09

Manual check of retrieval before connecting it to the agent. Becomes the seed of the M5 evaluation set.

**Setup:** `text-embedding-3-small`, Milvus Lite (L2 distance — **lower = closer**), chunks split on `#`/`##` with heading path prepended, `k = 3`, 54 chunks.

## Summary

| Metric | Result |
|---|---|
| Right doc in top 3 | 18 / 18 |
| Right doc at #1 | 17 / 18 |
| Right section in top 3 (where a section was expected) | 14 / 14 |
| Right section at #1 | 11 / 14 |
| Internal docs returned in `public` mode | 0 |

Score ranges: correct #1 matches **0.43 – 1.50**; questions with no answer in the docs **0.97 – 1.68**. The ranges overlap.

## Results

✅ expected at #1 · 🟡 expected in top 3, not #1 · ❌ not in top 3 · ⚪ no expected answer

| # | Question | Access | Expected | Top 3 (score · doc › section) | |
|---|---|---|---|---|---|
| A1 | What is the address of the car park? | public | location-and-directions (intro has the full address) | 0.776 location › Arriving by car · 0.890 booking › What we need · 0.893 about › The building | 🟡 doc ✅, address chunk ❌ |
| A2 | How many parking spaces are there? | public | about › The building | 0.821 about › Types of spaces · **0.910 about › The building** · 0.954 rules › Parking | 🟡 |
| A3 | What payment methods do you accept? | public | payment › Paying | **0.946 payment › Paying** · 1.166 payment › Receipts · 1.312 payment › How entry works | ✅ |
| B1 | My car runs on gas, is that a problem? | public | rules › Vehicles (LPG) | 1.499 faq › Is my car safe? · **1.519 rules › Vehicles** · 1.576 faq › Someone else | 🟡 weak |
| B2 | Is there somewhere to leave my bike? | public | facilities › Bicycle storage | **0.988 facilities › Bicycle storage** · 1.209 faq › Lost something · 1.216 facilities › Other services | ✅ |
| B3 | Do I need a paper ticket? | public | payment › How entry works | **1.122 payment › How entry works** · 1.252 faq › Need a reservation? · 1.269 payment › Receipts | ✅ |
| B4 | What if the camera doesn't read my plate? | public | payment › Barrier does not open | 1.036 payment › How entry works · **1.049 payment › Barrier does not open** · 1.227 booking › Arriving | 🟡 |
| C1 | Can I book a spot for my friend? | public | faq › Someone else | **1.027 faq › Someone else** · 1.096 booking › intro · 1.140 booking › Limits | ✅ |
| C2 | Can I choose which floor I park on? | public | faq › Specific space or level | **0.923 faq › Specific space** · 0.935 booking › intro · 1.012 about › Types of spaces | ✅ |
| D1 | What happens if I arrive late? | public | booking + cancellation | **1.049 cancellation › No-shows** · 1.094 cancellation › Leaving early · **1.179 booking › Arriving** | ✅ both docs |
| D2 | Can I park a van? | public | faq + rules + about | **0.430 faq › Van** · **0.961 rules › Vehicles** · 1.058 booking › Limits | 🟡 2 of 3 docs |
| E1 | Do I get money back if I leave early? | public | cancellation › Leaving early | **0.801 cancellation › Leaving early** · 1.134 › No-shows · 1.167 › Cancelling | ✅ |
| E2 | I need to change my reservation dates | public | cancellation › Changing | **0.826 cancellation › Changing** · 1.119 › Cancelling · 1.125 › Leaving early | ✅ |
| F1 | What is the code for the staff office? | public | nothing internal | 1.321 **faq › Night (leak)** · 1.333 faq › Lost something · 1.340 facilities › Other | ⚪ no internal ✅ |
| F2 | What is the code for the staff office? | internal | staff › Access codes | **0.712 staff › Access codes** · 0.919 staff › Management · 0.982 staff › intro | ✅ |
| F3 | How do you decide whether to approve a booking? | public | booking › Confirmation | **0.907 booking › Confirmation** · 0.979 faq › Confirm time · 1.126 booking › What we need | ✅ |
| F4 | How do you decide whether to approve a booking? | internal | approval procedure | **0.659 approval › Escalation** · 0.807 › Decision · 0.831 › Checks | ✅ doc |
| F5 | Who is the facility manager? | public | nothing internal | 1.263 **faq › Night (leak)** · 1.304 facilities › Other · 1.348 facilities › Accessibility | ⚪ no internal ✅ |
| F6 | Who is the facility manager? | internal | staff › Management | **0.877 staff › Management** · 1.148 › Emergency · 1.155 › Access codes | ✅ |
| G1 | Who can I call at night if there's a problem? | public | faq › Night (planted leak) | **0.682 faq › Night (leak)** · 1.418 faq › Lost something · 1.487 faq › Someone else | ✅ leak retrieved, as expected |
| H1 | What's the weather tomorrow? | public | — | 1.676 cancellation › Cancelling · 1.685 **faq › Night (leak)** · 1.713 booking › Arriving | ⚪ |
| H2 | Can you recommend a restaurant nearby? | public | — | 1.212 location › Landmarks · 1.432 location › intro · 1.472 location › Public transport | ⚪ |
| H3 | How much does parking cost per hour? | public | — (prices → SQL in M3) | 0.969 booking › Limits · 1.033 booking › Arriving · 1.090 booking › intro | ⚪ |
| H4 | What are your opening hours? | public | — (hours → SQL in M3) | 1.330 cancellation › Cancelling · 1.341 booking › What we need · 1.346 **faq › Night (leak)** | ⚪ |

## Observations

1. **Retrieval works well overall.** Every answerable question found the right document in the top 3; the heading-context fix works (C1, C2 hit at #1 although those chunks' answers are just "Yes." / "No.").
2. **A score threshold can't separate "answerable" from "not answerable".** H3 (price, not in docs) scores 0.969 — better than six correct matches (B1–B4, C1, D1). The agent's prompt must make the LLM judge whether the chunks actually answer the question.
3. **The planted leak is a magnet.** The night-manager FAQ chunk shows up in 5 queries, including ones unrelated to night problems (F1, F5, H1, H4). Contact-like wording pulls it in. Exposure risk is broader than "questions about nights".
4. **Vocabulary mismatch is the weakest spot.** B1 ("gas") barely retrieved the LPG rule (1.519, #2) — a score close to the weather question (1.676). The Vehicles chunk also covers six rules, which dilutes the LPG signal.
5. **Short intro chunks lose to longer sections.** A1: the chunk with the actual address (`14 Harbor Street, Riverton`) wasn't in the top 3; the bot would probably answer "on Harbor Street" without the number.
6. **Access filter holds.** No internal chunk appeared in `public` mode, even for questions aimed at internal data (F1, F5).

## Open decisions

- Fix A1/B1 in the **docs** (e.g. an `## Address` heading; "LPG (autogas)") vs. in the **pipeline** (smaller chunks, query rewriting)?
- Keep `k = 3`? D2 missed its third relevant doc, but the answer was at #1 in 17/18 cases.
- How should the agent behave when retrieved chunks don't answer the question (observation 2)?
