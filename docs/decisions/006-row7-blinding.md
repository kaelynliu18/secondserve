# 006: What "blind" means for scoreboard row 7

Date: 2026-10-10. Status: accepted (judgement delegated by the user).

## Context

Row 7 compares the model's top pick and a generic checklist with blind expert annotation.
The expert is the athlete, who also builds the model.

## Choice

Blind means **blind to every model output, fixed before the ranking exists**:

1. Before the first M6 sweep runs on a capture, the user watches only the raw video of that
   capture and writes down the top fix and a ranked top three, using the lever list from
   design section 8.1 plus "other".
2. That annotation is committed as `results/annotations/<session>.json`
   before any ranking is
   computed. Git history proves the order.
3. The generic checklist baseline is also fixed in advance: a written rule that picks the
   lever furthest from a published reference value, committed before M6.
4. Captures are given random IDs so that later sessions are annotated without knowing the
   session date or what was trained since.

## Why

- Self-annotation cannot be blind to the athlete, but it can be blind to the model, which is
  the bias that matters for this row. The commit order makes that checkable.
- One expert is a weak reference. If a second coach is available, add their blind annotation
  as a second line on the row rather than replacing the user's.
