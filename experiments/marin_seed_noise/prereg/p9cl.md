# Part 9C-L preregistration: single-bucket deletions on the Llama swarms (GPU, cap $160)

Author: Deepak Buddha. Written 2026-12-24, before any accuracy of a Llama deletion or baseline checkpoint was scored or read.

## Ask

Part 9 analysis C (protocol Part 9.2, analysis C) asks whether a data bucket that matters for corpus perplexity also matters for downstream accuracy. For each of the 39 single-bucket deletions it compares the change in Uncheatable BPB with the change in accuracy, both measured against the proportional mixture. Amendment 9.7 ran it on Qwen3 360M/1.6B only, because the Llama deletion runs did not fit the budget. On Qwen3 the test had little power: only 4 of 39 deletions moved accuracy by more than 2 seed SDs, and the Spearman correlation of the two changes was +0.04 (p = 0.82) for Uncheatable and +0.31 (p = 0.057) for OBE Easy BPB (`results/p9_swarm.json`, `C_deletions`). This part runs the same analysis on the two Llama swarms.

## What is known before this file

- The BPB side is public. `mariner-data` has Uncheatable and OBE Easy BPB for every deletion at both Llama sizes, and earlier parts (3, 26) read those columns. No accuracy of a Llama deletion or of a Llama `baseline_*` run has been scored by this study.
- Llama accuracy noise from the 10 repeats (`results/p9_swarm.json`, `E_noise`): accuracy macro seed SD 0.00247 at 160M/1.2B and 0.00332 at 200M/6B; Uncheatable 0.00114 and 0.00119.
- `baseline_proportional` was never scored at either Llama size, so the Part 9 reference at Llama is the 10 repeats alone (`n_base` 10).

## Data

- Checkpoints: `Calvin-Xu/mariner-swarm-llama-160m-1p2b@718721b6` and `Calvin-Xu/mariner-swarm-llama-200m-6b@e211cb4b`, the Part 9 pins in `pod/p9/p9_runner.py`.
- Items (85): the 39 `deletion_*` folders at each size, `baseline_proportional`, `baseline_stratified` and `baseline_unimax` at each size, and `baseline_olmix_loglinear` at 160M (it does not exist at 200M/6B). These are the deletion and baseline items of the Part 9 queue `pod/p9/queue_main_llama.json`, unchanged.
- Order: the two `baseline_proportional` items first, then the other 83 in the order of `numpy.random.default_rng(9031).permutation`, written to `pod/p9/queue_llama_deletions.json` before launch.

## Harness

The Part 9 Llama path, unchanged: `allenai/OLMo-Eval@b0cb464f`, the official vLLM provider, BF16, `batching.chunk_size=2048`, the 16 `RC` specs of `pod/p9/p9_runner.py` (68,830 instances), and one official process per H100, as in Parts 24 and 28 (launcher `pod/p9/launch_p9cl.py`, adapted from `pod/p24/launch_p24.py`). Scoring uses `p9_extract.py` and the Part 9 task filter (`kept_units` in `results/p9_swarm.json`), unchanged.

## Analysis (Part 9.2 analysis C, unchanged)

For each Llama size, with the reference R = mean of the 10 repeats and `baseline_proportional`:

- dx = metric(deletion) minus metric(R), dy = accuracy macro(deletion) minus accuracy macro(R), with BPB negated so that higher is better on both sides (as `p9_swarm.py` does).
- Report the Spearman correlation of dx and dy with its p-value, for Uncheatable (primary) and OBE Easy BPB (secondary).
- A change is "big" when it exceeds 2 sd, with sd = seed SD times sqrt(1 + 1/n_ref). Report how many deletions are big on each metric, how many are big on both, and how many of those agree in sign.
- Code: `p9_swarm.py`, `C_deletions`, unchanged. The new Llama units enter through `p9_extract.py`.

Reading rules, fixed now:

- Power: if fewer than 8 deletions are big on accuracy at a size, that size's test is labeled "underpowered", whatever its Spearman.
- Otherwise, a Spearman whose p-value is below 0.05 is reported as "accuracy and BPB changes agree (or disagree)" by its sign; else "no relation detected".
- The baselines other than `baseline_proportional` are exploratory: their accuracy is reported beside their BPB and is not part of any test.

Forecast: underpowered at both sizes, as on Qwen3, with at most 6 deletions big on accuracy at either size.

## Budget and stopping

- Cap $160. Six single-H100 Community Cloud pods at $2.69 per hour, each with a hard stop at 6.5 hours (worst case $106). If Community Cloud has no H100, Secure Cloud at $4.39 per hour, with fewer pods or shorter hard stops so the worst case stays under the cap.
- The analysed set is every item that completed before the hard stops. The cut depends only on the clock, never on an outcome. A size with fewer than 30 completed deletions is reported descriptively, with no label.
- Outputs go to `dbuddha/marin-p9-work` under `outputs/llama_deletions/`, then to `dbuddha/marin-seed-noise-evals` under `part9_llama_deletions/`. The two `baseline_proportional` items lead the queue so the reference is complete even if the run is cut short.

## Amendment 1 (2026-12-24, before any pod)

The pods run without a Hugging Face token. Each pod opens SSH only; this machine copies the scripts in, starts the job (`pod/p9/p9cl_pod.sh`) and pulls the outputs back with rsync. The runner gets a `P9_NO_HUB` switch that skips the Hub resume list and the Hub uploads; the eval path is unchanged. Without a shared claim list, pod j takes the queue items whose position i has i mod 6 = j, so queue order is kept inside each pod and the two `baseline_proportional` items run first on pods 0 and 1. Each pod removes itself after 7 hours, and a watchdog on this machine terminates it at the same time (worst case 6 x 7.1 h x $2.69 = $114). The outputs are published to `dbuddha/marin-seed-noise-evals` after the run.

## Amendment 2 (2026-12-24, before any scoring)

Community Cloud had no H100 for an SSH pod, so the pods run on Secure Cloud at $4.39 per hour. Part 9 found the official harness CPU-bound at one process per H100 (two processes failed the 9.9 gate), so the cost stays about $1.8 per checkpoint. To keep the worst case under the $160 cap, the 5 exploratory baselines (`baseline_stratified`, `baseline_unimax` at both sizes and `baseline_olmix_loglinear` at 160M) leave the queue, which keeps its order and now has 80 items: the two `baseline_proportional` items and the 78 deletions. Five pods take positions i mod 5 = j (16 items each), each with a 7-hour self-removal and runner deadline of 6.6 hours (worst case 5 x 7.1 h x $4.39 = $155). No test changes.

## Correction to the first version (commit `e37c3bf`, 2026-12-24 04:12 UTC, before any pod)

Three minutes after the first commit, the Harness line was changed in place from two official processes per H100 at `gpu_memory_utilization=0.42` to one process, because the two-process setup failed the 9.9 gate in Part 9, and the budget line was changed from four Secure Cloud pods to six Community Cloud pods. Both changes came before any pod started.

## Amendment 3 (2026-12-24, after a failed launch, before any checkpoint was scored)

The SSH pods of Amendment 1 (`pod/rp.py`, `pod/p9/p9cl_start.sh`, log in `pod/p9/pods_log_p9cl.txt`) started between 04:25 and 04:32 UTC on Secure Cloud and were terminated at 04:54 UTC. Without a token, Hugging Face rate-limited pods 1 to 4 (HTTP 429) on their first task loads; pod 1's first item also failed twice when vLLM started (GPU memory still held after a restart), and pod 0's runner did not start after an in-place script update. No checkpoint finished scoring. A runner change made during that attempt (`P9_NO_HUB` pods read the task datasets from the local cache offline after their first successful run) applies only to token-free pods.

The relaunch uses the Part 24 path with a write token: `pod/p9/launch_p9cl.py`, a shared claim queue on `dbuddha/marin-p9-work` instead of the fixed i mod 5 split, so pods share the work, and five Secure Cloud pods (Community Cloud if it has stock) with a 7-hour hard stop (worst case 5 x 7.1 h x $4.39 = $155). The runner skips an item that cannot finish before its deadline, so the last few queue positions may be cut by the clock; those positions were fixed in advance.

Disclosure for the analysis, from `mariner-data`: the Llama repeats vary `trainer_seed` (10000 to 10009) with `data_seed` unset, so each repeat changes both initialization and data order. The 160M deletions leave both seeds unset, the 200M deletions use `data_seed` 800000 to 800038 with `trainer_seed` 0, and `baseline_proportional` uses 0 and 0. Each deletion is one run, so the 2 sd rule treats it as one draw from the repeat noise. Once `baseline_proportional` is scored, the reference has 11 runs (`n_base` 11). The new units go to `results/p9cl_units.json` and are merged into the Part 9 units with a check that no key collides. Primary results follow the rules above; a sensitivity row with the 10 repeats alone (`n_base` 10) is reported beside them.

## Amendment 4 (2026-12-24, during the relaunch, before any output was read)

A read-only audit of the running relaunch found these gaps. All are fixed before any accuracy of this part was opened.

- Cost. The relaunch was started with the launcher's spent figure at 0, so its $155 worst case left out the first launch (about $9.50), and RunPod bills $4.411 per hour, not $4.39. The local watchdogs now terminate each pod at its start plus 24,500 s instead of 25,500 s, so the worst case for the whole part is about $159.60. A runner starts no item after its start plus 21,450 s (`p9_runner.py`: deadline 23,700 s minus 1.3 x 1,500 s minus 300 s), so its last item ends near its start plus 22,850 to 23,150 s. Runners started 70 to 505 s after their pods, so pods end near pod start plus 23,000 to 23,700 s, at least 800 s before the new watchdog time. The normal schedule is not cut.
- Duplicates. The claim step checks for a claim file and then writes it, so two pods can score one item. If that happens, a complete copy (68,830 instances) is kept over an incomplete one, then the copy from the lower pod index, and the others are listed in `results/p9cl_analysis.json`. The rule does not depend on any result.
- Incomplete outputs. `p9cl_analysis.py` now drops any new output with fewer than 68,830 instances before every step, including the sign counts and the exploratory baselines, not only inside `p9_swarm.py`.
- Output path. The pods write `outputs/p9cl_<j>/<swarm>/<label>.json.gz` on `dbuddha/marin-p9-work`, not `outputs/llama_deletions/`. The copy to `dbuddha/marin-seed-noise-evals` is unchanged.
- Queue fields. The items carry `ref: true` and `est_sec: 1500`, as in the Part 9 `queue_main_llama_off*` queues; the items and their order are as written above.
- Clock cut. Each pod holds up to two claims ahead of the item it is scoring, and a pod past its deadline skips the unclaimed items it meets. So which late items are cut depends on pod timing as well as queue position. It does not depend on any outcome.
- The reading rules give a label for OBE Easy too. That label is secondary, as the analysis section says, and is reported as such.
