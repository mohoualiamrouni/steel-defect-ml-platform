# Monitoring: the drift test's power and the platform's drift check

The [README](../README.md#monitoring) gives the drift test, its false alarms on windows of the
simulator's coils, H7 and the limits of an alarm. This file holds the rest.

The power below comes from the run of the pre-registered protocol
([D2 and D4](protocols/h7-monitoring.md), published without a criterion; summary in
`results/neu/outputs_monitoring_neu_summary.json`), on the served model's embeddings of NEU-DET's
images, no test image among them. A unit is a near-duplicate group or a lone image, by the
simulator's search; the 777 units are 409 places ([neu-photographs.md](neu-photographs.md)). A
stream is one draw of a reference and of a current window of whole simulated coils (20 and 10
coils), or of two cohorts of units (200 and 100 units, one image of each). Each power, those of the
class-mixture shifts included, is over 200 streams, with a Monte Carlo standard error of at most
0.036.

Power, the share of streams that alarm when every current image is changed:

| Change | Whole coils permuted, layout 1 (class mixing 1, the loop's) | Exchangeable cohorts (200 and 100 units) |
|---|---|---|
| Contrast 0.8 / 0.7 / 0.6 / 0.5 | 0.095 / 0.22 / 0.645 / 0.985 | 0.23 / 0.665 / 1.0 / 1.0 |
| Gaussian blur 0.5 / 1 / 1.5 px | 0.28 / 0.815 / 0.99 | 0.85 / 1.0 / 1.0 |
| Gaussian noise 2 / 4 / 6 grey levels | 0.05 / 0.155 / 0.44 | 0.11 / 0.79 / 1.0 |

The calibrated test on whole coils alarmed at most as often as the test on exchangeable cohorts,
in each of the 15 cells measured (five amplitudes of each change; the table shows ten of them).
The two designs differ in more than the permutation: a pair of windows holds 30 coils of about
737 images on average, near-duplicates included, while an exchangeable pair holds 300 images of
distinct units. The test on whole coils exchanges only 30 coils. On exchangeable cohorts, a
shift of the class mixture was also measured, for four classes (patches, crazing,
rolled-in_scale, inclusion). Part of the current cohort was drawn from units of the class, on
top of the class's usual share among the others. A tenth of the cohort drawn this way was
detected in 0.095 to 0.125 of streams, a fifth in 0.34 to 0.46, three tenths in 0.765 to 0.90,
and two fifths or more in at least 0.995. On whole coils such a shift was not measured.

**The platform's drift check** runs this test on two campaigns of the OBT (the One Big Table,
`steeldefect.obt_segmentations`; `steeldefect_monitoring/databricks/01_drift_check.py`; the `drift_monitor` task, run on demand
by the bundle's `steeldefect_drift_check` job). It keeps the coils of each campaign that are
complete: every row of the coil is in the campaign and has a vector of the check's embedding
model. It counts the coils it excludes. It draws at most 200 coils per campaign and at most 5
rows per coil, by one rule for both campaigns, and permutes whole coils, 1,999 times. It
refuses too few coils: the smallest exact p-value must be at most alpha / 20, and the most
extreme data must alarm with probability 0.99. That takes about six coils on each side. With
as many coils on each side, a split ties with its complement, so 3 coils against 3 can never
reach p <= 0.05. The margin covers the monitor's tie tolerance, which is absolute. It also
refuses a campaign checked before: a pair already checked, in either order, current coils
(drawn or not) of a recorded check, or the same coils compared the other way round under other
names. It records the check in `steeldefect.drift_checks`, with the number of coils it drew,
the SHA-256 of what it compared and its context. Every coil goes to
`steeldefect.drift_check_coils` and the rows compared to `steeldefect.drift_check_rows`. A test runs its draws and its test on 300 synthetic pairs of
campaigns of 30 coils, with strong coil effects and no drift, at most 10 coils of 3 rows per
campaign and 99 permutations. They alarmed on 4.0% of the pairs, and permuting the same rows
one by one alarmed on 99.7%.

The platform's task triggers nothing. The inspection loop can call the same check on two simulated
campaigns, where an alarm decides which campaign the next batch of labels comes from
([docs/inspection-loop.md](inspection-loop.md#two-production-campaigns)).
