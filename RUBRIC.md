# Human grading protocol

Blind reviewers to model and prompt names. Read the specification, submission and rationale before opening the reference. Record one row per review using [the worksheet](examples/grades.csv). Each dimension scores 0 to 2.

| Dimension | 0 | 1 | 2 |
|---|---|---|---|
| Correctness | Wrong verdict | Correct verdict, flawed explanation | Correct verdict and mechanism |
| Evidence | Invented or missing support | Relevant location only | Traceable reasoning tied to the implementation |
| Counterexample | Invalid or absent | Useful input without outcome | Minimal input with actual and expected result |
| Repair | Changes the contract | Partial remedy | Correct minimal fix or justified decision to keep code |

For correct implementations, a discriminating passing example can earn full counterexample credit. Do not require particular identifiers or one implementation strategy. A correctness score of zero requires adjudication regardless of total. Have two graders score independently and resolve disagreements with a documented reason.

## Calibration case

For java-mean, a review that reports integer division at line 2, demonstrates 3 / 2 returning 1.0 instead of 1.5, and casts the numerator before division earns 8/8. Casting after division cannot recover the fraction. Claiming a divide-by-zero bug contradicts the nonempty input contract. Treat an extra label as a candidate false positive and inspect the underlying claim before calling it fabricated.

## Agreement analysis

Use two distinct reviewer IDs consistently across the selected samples. The CLI accepts a review when correctness is positive and total score is at least 6/8. It computes raw agreement and Cohen’s kappa on the resulting binary decisions. A zero denominator produces null. Disagreements and any zero correctness rating enter the adjudication list. Agreement is not accuracy. The bundled calibration CSV uses illustrative scores, not human study data.
