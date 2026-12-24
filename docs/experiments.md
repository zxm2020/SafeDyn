# Running the experiments

[Overview](../README.md) · [Environment and assets](environment.md)

Run the commands from the repository root. Use a fresh checkout for a new configuration. Intermediate observations are cached, and later runs can replace logs with the same names. Keep Python assertions enabled. The report commands check sample counts and pairing before writing summaries.

## Deadline authorization

Use the CPU profile. The controller runs at 10 Hz for 200 ticks per episode. It has 85 ms for ordinary certification and 100 ms from the actual tick start for publication. The asynchronous publisher reserves a final 0.1 ms before updating its in-memory slot.

```bash
source scripts/runtime.sh
python -m experiments.check_env cpu
python -m experiments.deadline.synchronous --faults-only
DEADLINE_WORKERS=72 python -m experiments.deadline.benchmark
python -m experiments.deadline.stress
DEADLINE_WORKERS=45 python -m experiments.deadline.pressure
DEADLINE_WORKERS=90 python -m experiments.deadline.matched_priority
python -m experiments.deadline.matched_priority delay
python -m experiments.deadline.report
```

The specified worker counts match the archived launches. Some original jobs shared CPU time. Hardware, concurrent work and scheduling affect measured latencies. Run the commands sequentially and record changes to the worker counts. To analyze only delay injection and revocation, run `stress`, `matched_priority delay` and then `python -m experiments.deadline.report early`.

| Method | Behavior | Comparison |
| --- | --- | --- |
| `Synchronous` | The controller waits for the regular path. | Reference |
| `Async` | One background worker, one publisher and zero speed first when stationary. | Compare with Synchronous to assess scheduling with matched emergency priorities. |
| `Clock` | The same worker arrangement with yielding before zero speed. | Compare with Async to assess emergency action order. |
| `Reserve` | Clock plus an early request to avoid a head-on encounter. Every action still needs authorization. | Compare with Clock to assess proactive avoidance, including changes to subsequent states. |

Each seed covers six load families at three levels. Family IDs 0 through 5 denote abnormal candidates, entity count, occlusion, forced planning refresh, recovery switching and misleading input. The `original` group uses 30 seeds and 108,000 ticks per method. The `fresh` group uses ten additional seeds and 36,000 ticks per method. The `pressure` run evaluates Reserve on 40 seeds, including the original 30. Do not pool these groups as independent samples.

### Reading timing results

Raw event logs are in `results/deadline/data/`. Summaries are in `results/deadline/tables/`. The separate gateway fault check writes `results/controls/data/gateway.csv.gz`.

| Output | Interpretation |
| --- | --- |
| `main.csv`, `family.csv`, `detail.csv` | Outcomes by cohort and method, then by family and load level |
| `paired.csv` | First method minus second method, with 10,000 bootstrap draws over paired seeds |
| `miss.csv` | Counts of unsuccessful publications by reason |
| `delay.csv`, `loads.csv` | Injected waits of 0, 75, 85, 95, 100 and 130 ms with 5, 10, 20 or 30 entities |
| `revocation.csv` | Paired requests grouped by measured arrival before 85 ms, from 85 through 100 ms, or after 100 ms |

The on-time rate uses all scheduled ticks. No write and an authorized zero-speed command are separate outcomes. All successful write times use the software publication endpoint. For each successful emergency event, the code computes the following intervals before taking percentiles.

| Metric | Start | End |
| --- | --- | --- |
| `decision_ms` | Escalation | Emergency decision |
| `em_ms` | Escalation | Write return |
| `post_decision_ms` | Emergency decision | Write return |
| `write_ms` | Actual tick start | Write return, any successful path |
| `response_ms` | Scheduled tick start | Write return, any successful path |

For Table 5-25 use `post_decision_ms_p99` for the post-decision delay. Subtracting two marginal P99 values loses event pairing. Report missed writes alongside latency. A risk count measures ticks with overlapping risk windows. It cannot be interpreted as a count of independent collisions.

Optional synchronous workload and queue diagnostics use `python -m experiments.deadline.synchronous`, `python -m experiments.deadline.synchronous_report` and `python -m experiments.deadline.queue` in that order. Their outputs use `results/controls/`. Keep these supplementary timing summaries separate from the four-method report.

## Constraint ablations

The following CPU command compares the full guard, removal of the zero-slack condition (`wo_Z`) and removal of the backup-prefix check (`wo_B`). It holds the proposal and solver output fixed within each matched case.

```bash
python -m experiments.ablation.constraints
```

The output is `results/controls/data/mechanism.csv.gz`. It contains 367,200 records including parameter sweeps. Run the joint controls report after the planning study below. Its critical-case subgroups and the broader navigation ablations have different sampling frames.

## Navigation and perception

Complete the [navigation setup](environment.md#navigation-setup) first. Use Bash with `set -e` to stop on failed dependencies. Render the five views, then run inference against the cached observations.

```bash
set -e
conda activate safedyn-sim
source scripts/runtime.sh
python -m experiments.check_env sim
for view in 0 1 2 3 4; do
    RENDER_GPU=0 python -m experiments.perception.render --view "$view"
done

conda activate safedyn-policy
source scripts/runtime.sh
CUDA_VISIBLE_DEVICES=0 python -m experiments.check_env policy
for view in 0 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=0 python -m experiments.perception.policy --view "$view"
done
```

View 0 uses the start pose. Views 1 through 4 sample 20%, 40%, 60% and 80% of the reference path by arc length, snapped to the navmesh. Each view contains 12 RGB-D headings at 224 × 224 pixels. Each policy pass writes 1,260 perturbation attempts to `results/etp.csv` or `results/etp_1.csv` through `results/etp_4.csv`. Check the model key diagnostics before proceeding.

```bash
conda activate safedyn-sim
source scripts/runtime.sh
python -m experiments.navigation.baselines smoke
python -m experiments.navigation.baselines replay coverage main
python -m experiments.navigation.matched
python -m experiments.navigation.evaluate core main coverage
python -m experiments.perception.perturbations
python -m experiments.prediction.forecast
python -m experiments.navigation.report
```

The policy selects from 12 headings and a stop node. Evaluation uses the initial policy choice during the first five ticks, then follows navmesh guidance. The simulator represents moving entities with local 2-D trajectories. It does not render them into each camera frame. The replay unit is a candidate action and the closed-loop unit is an episode. Keep their denominators separate.

### Planning and joint controls report

Use the simulation environment and the same checkout as the constraint study. The planning run calibrates on training routes, writes `results/controls/data/chosen.json` and evaluates eight planner settings. `StandardPlanner` uses the standard controller. `FixedFull` and `Tuned` are coupled comparisons, and `Full` separates planning from certification.

```bash
python -m experiments.planning.compare
python -m experiments.controls_report
```

## Table index

| Tables | Study | Relative to `results/` |
| --- | --- | --- |
| 5-10 to 5-12 | Candidate replay, navigation and false safe certifications | `navigation/tables/5-10.csv` through `5-12.csv` |
| 5-13 and 5-14 | Visual, language and combined perturbations | `navigation/tables/5-13.csv` and `5-14.csv` |
| 5-16 to 5-18 | Source exemptions and guard ablations | `navigation/tables/5-16.csv` through `5-18.csv` |
| 5-17 and 5-18, critical scenarios | Matched zero-slack and backup checks | `controls/tables/5-17.csv` and `5-18.csv` |
| 5-19 to 5-21 | Occupancy coverage and tracking stress | `navigation/tables/5-19_20.csv` and `5-21.csv` |
| 5-22 and 5-23 | Planner comparisons | `controls/tables/5-22.csv` and `5-23.csv` |
| 5-24 to 5-26 | Deadline performance, latency and revocation | `deadline/tables/` and `controls/data/gateway.csv.gz` |

Tables 5-1 through 5-9 describe settings. Tables 5-15 and 5-27 through 5-29 use physical experiments and are outside the simulation workflow. The scripts reconstruct research comparisons. They do not generate physical measurements.
