# Report materials (Group 10)

Drop anything the report needs here. Harry integrates it into `report/report.tex`.
You do not need to touch LaTeX.

## Folders

| Folder | What goes in | File naming |
|---|---|---|
| `figures/` | PNG/PDF figures and screenshots | `<section>_<short-name>.png`, e.g. `s4_cov_green_wide.png`, `s4_loss_act200k.png`, `s2_viz_first_frame.png` |
| `tables/` | result tables (CSV, Markdown or plain text is fine) | `<section>_<short-name>.csv` |
| `notes/` | text for your part (Markdown or plain text, rough is fine) | `<your-name>_<topic>.md` |

## Rules

- **No datasets, checkpoints or videos here** (spec Sec. 7: large artifacts go to Hugging Face).
  Keep each file under ~5 MB.
- Only numbers from the environment **after the TA 12/14 hotfix**. Older numbers are void.
- For every number, write where it comes from (rollout log file name, checkpoint, seed),
  so it can be cross-checked against `docs/G10_resources.md`.
- Push to a branch and tell Harry, or send the files to Harry directly.

## Who provides what (from Ethan's task split)

| Section | Owner | Due |
|---|---|---|
| 1 Task description + related work | Harry | 12/18 |
| 2 Data collection (+ visualizer screenshots) | Harry | 12/18 |
| 3 Policy training | Ethan | draft 12/17, final 12/19 |
| 4.1 Data quality analysis (verify / compare / coverage figures) | Hatguy | 12/19 |
| 4.2 Results, loss curves, rollout screenshots, failure breakdown | Ethan | 12/19 |
| 5 Discussion, 6 Work distribution, 7 Resources | report team | 12/20 |
| Full draft / final PDF | Harry | 12/20 / 12/21 |
