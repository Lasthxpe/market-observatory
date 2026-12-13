# Research Journal

These are curated accounts of simulations. The public reports contain the observations and their limits. The underlying histories and trained states remain private.

- [EXP-003 · How leadership changed in two markets](EXP-003.md) · [Journal page](https://lasthxpe.github.io/market-observatory/experiments/exp-003/) · [Reproduction guide](../docs/inventory.md)
- [EXP-001 · Do initially identical agents develop different behaviors?](EXP-001.md)
- [EXP-002 · What carries over when the market restarts?](EXP-002.md)

## Add a study

1. Copy the [template](TEMPLATE.md) to a private drafting area **outside the checkout**. Assign the next unused ID. Keep the ID stable across revisions. Give the experiment date and revision date separately. Mark missing information as unknown.
2. Preserve the disclosure immediately after the title. If contributions, credentials or review status change, pause publication to revise the disclosure with the author across all surfaces. The shared text is in [disclosure.txt](../site/disclosure.txt).
3. Separate the question, dated predictions, measurements, interpretations and alternative explanations. Label retrospective analyses. Record uncertainty, failed predictions and unsuccessful runs. Give the window and denominator for every measure. Count independent markets separately from interacting agents, repeated windows or branches sharing a trained population.
4. Check each number against its evidence and keep a private record of the calculation and exact proposed wording. Include commands actually tested and describe what a reader cannot recover. Leave out unsupported results. Keep private prompts, raw data, generated output and personal details outside the repository.
5. Place the reviewed Markdown in this directory as `EXP-NNN.md`, replacing NNN with the numeric ID. Follow the heading, disclosure and six metadata lines of the existing reports. Use plain paragraphs, second- or third-level headings, bullets, simple tables, bold text, inline code and fenced shell examples. Use an ISO calendar date when known.
6. Link the report here and register its ID in `REPORTS` in [site/build.py](../site/build.py). Review the public file list and update the approved SHA-256 values in `site/reviewed.json` following the [publication guide](../docs/publication.md). Run `python site/build.py` and `python site/preview.py` from the project root. Check both the index and the direct report link. Review every proposed public change before deployment.

## Evidence labels

- **Proposed protocol** means a question and procedure with no verified result.
- **Completed** means a run reached the stated endpoint and the relevant evidence was checked. Describe incomplete attempts and deviations explicitly.
- **Exploratory** marks an analysis whose choices were informed by the observations or lack a recorded prediction.
- **Replicated** requires an independent execution and analysis testing the same defined claim, with methods, comparable measures and a documented assessment of agreement. A deterministic replay or a branch from the original checkpoint does not qualify.
- **Corrected** marks a substantive change to a previous public claim. Keep the evidence label too.

## Update a conclusion

Preserve the earlier wording and record the new wording, reason, date, version, affected ID and impact on the interpretation. Add the change to the study’s revision log and the public corrections log, then update the last revision date. An unexpected result merits documentation even if it contradicts an earlier prediction. Recheck affected claims and rerun the publication checks before release.
