# RUNBOOK

## Approve
Every day at about 07:30 Bangkok (00:30 UTC) you get
**"[Bounce Breakout] Approve 3 videos for YYYY-MM-DD #BATCH_ID"**.
Reply to it (keep `#BATCH_ID` in the subject or body), one command per line:

| Reply | Effect |
|---|---|
| `APPROVE` or `อนุมัติ` | approve all three |
| `APPROVE 1 3` | approve #1 and #3 only |
| `REJECT 2 too dark` or `ปฏิเสธ 2 มืดไป` | drop #2, make a replacement, email only the replacement |
| `REGEN 2` or `ทำใหม่ 2` | same as reject, no reason |

You can send several replies; each is read once. Replacements need their own `APPROVE`
(reply to the replacement email or the original, both carry the batch ID).

**Deadline: 18:00 Bangkok (11:00 UTC) the same day.** Posts go out at 18:22, 18:55 and 19:17 Bangkok. No reply = nothing is posted; you get a
"Skipped unapproved videos" email after the deadline.

## Pause everything (kill switch)
Create a file named `PAUSE` in the repo root (GitHub → Add file → Create new file → name `PAUSE`
→ Commit). Effects:
- `publish` posts nothing.
- Within the hour, the `:40` sweep pulls already-scheduled YouTube videos back to private (no publish time).
- Generation and approval emails continue, so you can resume without a gap.

Resume: delete the `PAUSE` file. Videos that were pulled back stay private; re-approve them by
replying `APPROVE n` before their slot, or leave them.

## Something failed
You get an email "[Bounce Breakout] FAILED: <job>" with the error. GitHub also emails the repo
owner when a workflow fails.
1. Open **Actions**, click the failed run, read the red step.
2. Open `runs/YYYY-MM-DD.json` for the step-by-step log (every agent's input/output summary).
3. Fix, then **Re-run jobs** or run the workflow by hand (Actions → workflow → Run workflow).

| Symptom | Fix |
|---|---|
| `missing GitHub Actions secret(s): X` | Add secret X (Settings → Secrets → Actions). |
| `YouTube token refresh failed (HTTP 400)` | Refresh token revoked/expired. Make sure the OAuth app is "In production", rerun `scripts/get_youtube_token.py`, update `YT_REFRESH_TOKEN`. |
| `quotaExceeded` from YouTube | Wait until midnight Pacific time; the poll job retries on its next run. |
| `Reels start failed (HTTP 190/200)` | Page token invalid. Rerun `scripts/get_facebook_token.py`, update `FB_PAGE_TOKEN`. |
| `SMTP auth failed` / IMAP login error | App password removed or 2-Step Verification off. Create a new app password. Check IMAP is enabled. |
| `could not make video ... no seed` | Rare. Run **generate** again by hand with the date: a new seed salt is not needed, the designer retries with new levels. |
| `could not push state` | Two jobs collided. Re-run the job; state is rebased automatically. |
| Batch missing for a day | Actions → generate → Run workflow → date = that day (must be before its slots). |

## Regenerate a whole day
Delete `data/batches/<BATCH_ID>.json` (commit), then Actions → generate → Run workflow with the
date. The old levels stay in the registry, so the new videos are all different.

## Change slots, made-for-kids, deadline
Edit `config.json` (slots, `made_for_kids`, `approval_deadline_utc`). If `data/schedule.json`
exists (the Analyst moved slots), edit its `slots_utc` too. The Analyst moves slots at most once
a week (Mondays) and only after 12+ measured posts.

## Delete a post
YouTube Studio / Facebook Page → delete. Optionally add `"deleted": true` to its line in
`data/posts.jsonl` so the Analyst ignores it.

## Where things are
- Previews: GitHub Releases named `batch-<BATCH_ID>` (deleted after 10 days).
- Registries: `data/levels.jsonl`, `data/melodies.jsonl`, `data/titles.jsonl`, `data/history.jsonl`.
- Posts: `data/posts.jsonl`. Metrics: `data/metrics.jsonl`. Weights: `data/weights.json`.
- Logs: `runs/YYYY-MM-DD.json`.

## Rules the code enforces
Zero cost · original frames/sound/melody · never repeat a level · no publish without approval ·
secrets only in Actions secrets · honest physics (seed choice only) · `PAUSE` stops publishing.

## Short clip trial (29 Dec 2026 - 4 Jan 2027)
`trial` in `config.json` makes 2 short clips (about 30 s, first ring breaks within 4 s, 1.5-1.9 s outro that
loops) and 1 normal-length control per day; the control moves to another slot daily. After the last day the
planner goes back to normal by itself. To stop early, delete the `trial` key.
Compare arms with `relative` (YouTube's score against videos of similar length), not watched %, which is always
higher for shorter clips. Curves are in `data/retention.json`. Short clips are kept out of the format weights.
`generate` with `trial_swap=1` and a date adds short clips to a batch made earlier. The approved clips stay
scheduled until their replacements are approved.
