# Entering a commit into polynomial-multiplication-2025 (worked 2026-11-15)

Client: `sys.path.insert(0, r"<local>"); from fherma.config import load; from fherma.api import Api; c = Api(load())._client`
IMPL path `I = /kernels/polynomial-multiplication/implementations/rns-ntt-batched-cuda`, implementation_id `6af9a9a4b97be166849a35ec`.
Challenge `S = /challenges/polynomial-multiplication-2025`.

## Recipe (commit-pinned)
1. Make a submission for the commit (skip if one already exists — see `GET I/submissions`):
   `POST I/submissions` `{"source":{"kind":"git","repo":"<original-private-repo>","commit":"<sha>","path":"solution","token":"<PAT>"},"runtime":{"image":"cupqc","language":"cpp"}}`
2. Run it with 3 seeds (challenge requires seeds=3 at b128-n65536-w1747):
   `POST /submissions/<submission_id>/run` `{"points":[{"id":"B128-N65536-W1747","point":{"B":128,"N":65536,"W":1747},"seeds":[0,1,2]}]}`
   -> `{"id":<job_id>,"status":"queued"}`. ~10 min cooldown between runs ("Cooling period", retry_after_seconds).
3. Poll `GET I/submissions` (find entry by submission id; job `status` -> `done`; `runs[0].points[0].seconds.median`). Took ~5 min.
4. Check `GET S/qualifying-runs/<implementation_id>` (slug gives 404; use the id) -> the run shows `qualifies: true`.
5. Enter it: `POST S/adopt` `{"implementation_id":"6af9a9a4b97be166849a35ec","run_id":"<run_id>"}` -> `{"ok":true,"entered":true}`.
6. `GET S/leaderboard` -> `board.official[]`, match `implementation.id`. The board took ~2 min to update after adopt.

## Do NOT use
`POST S/benchmark {"implementation_id":...}` — it has no commit field and builds the implementation artifact's stored digest
(`artifacts[0].digest` = b12154b, the initial commit), not the latest commit. (It also creates a challenge submission; `POST S/submissions` needs implementation_id + submitter_id.)
If used by mistake, `POST /submissions/<id>/cancel {}` cancels it, but the board then shows "challenge run was withdrawn" until an adopt.

## Result for a1bcc6e8bef354e5067314b5403ad0c9560ed84d
submission 6af9ceb2b97be166849b61dd, job 6af9d857b97be166849b9370, run 6af9d864b97be166849b93d8,
fherma-gpu-rtx6000, 3/3 seeds passed, median 30.254799 ms (min 30.252, max 30.281). Leaderboard: official rank 2 (#1 gershon-bialer 21.505 ms, #3 was ivan-i 30.363 ms).
