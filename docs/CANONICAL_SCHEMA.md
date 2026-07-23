# Canonical schedule schema and synthetic data dictionary

This document is the single source of truth for the internal activity schema.
Upload mappings, validation, feature engineering, tests, and exports all use
these names. The application accepts different source headers, but it converts
them to this schema before analysis.

## Activity fields

| Field | Type | Required | Meaning and constraints |
|---|---|---:|---|
| `project_id` | string | history | Project grouping key. It is mandatory for grouped CV. |
| `activity_id` | string | yes | Unique ID within the dataset; predecessor references must match exactly. |
| `activity_name` | string | yes | Planner-readable description. |
| `wbs_path` | string | yes | `Project>Area>Discipline` hierarchy in the sample data. |
| `discipline` | category | yes | `CIVIL`, `MECH`, `PIPING`, `E&I`, `COMM`, or `PROC`. |
| `planned_start` | date | yes | Baseline/current planned start; parseable date. |
| `planned_finish` | date | yes | Must be on/after planned start. |
| `planned_duration` | number | yes | Non-negative elapsed schedule days. Zero is allowed for milestones. |
| `predecessors` | string | yes | Comma-separated `ID:FS+2`, `ID:SS-1`, or `ID:FF`; bare ID means `FS+0`. |
| `calendar` | category | yes | `5d`, `6d`, or `7d` work pattern label. CPM uses elapsed-day offsets in v1.0. |
| `contractor` | category | yes | Fictional executing organization. Unknown values are safely encoded. |
| `crew_size` | number | yes | Non-negative people assigned to the activity. |
| `procurement_dependency` | Boolean | yes | Material/equipment must arrive before execution. |
| `weather_sensitive` | Boolean | yes | Exposure to seasonal weather disruption. |
| `execution_season` | category | yes | `COOL`, `DRY`, or `MONSOON`, derived from planned start in generated data. |
| `complexity_score` | integer | yes | Planner-assigned ordinal score from 1 to 5. |
| `percent_complete` | number | live | Status as of `data_date`, between 0 and 100. |
| `data_date` | date | live | Status cut-off. |
| `actual_start` | date | optional | Populated only for started work. Explicitly forbidden as a model feature. |
| `actual_finish` | date | optional | Populated only for completed work. Explicitly forbidden as a model feature. |
| `delay_days` | integer | history only | Synthetic outcome/target. Explicitly forbidden as a model feature. |

The engine adds `early_start_day`, `early_finish_day`, `late_start_day`,
`late_finish_day`, `total_float`, `free_float`, `is_critical`,
`network_depth`, `predecessor_count`, and `successor_count`. Uploaded versions
of these fields are discarded and recalculated so the canonical CPM engine
remains authoritative.

## Parsing and mapping rules

- CSV and XLSX are allowed; executables and archives are rejected in the normal
  schedule upload path.
- Upload limits come from `config.yaml`: 25 MB and 10,000 rows by default.
- Headers are suggested using normalized string similarity and known aliases.
  Suggestions are not accepted silently: the user confirms dropdown mappings.
- A mapping profile is a small JSON file with a profile name and
  canonical-to-source column map. It can be downloaded and reused without any
  shared server-side write.
- ISO, `DD-MM-YYYY`, `MM/DD/YYYY`, and Excel serial dates are supported.
  Slash dates where both first values are 12 or below are reported as
  ambiguous and interpreted month-first.
- Numeric fields tolerate thousands separators. Boolean values accept common
  true/false forms (`yes/no`, `1/0`, `x/blank`).

## Synthetic contractors

| Contractor | Injected profile |
|---|---|
| Atlas EPC | Normal reliability; broad discipline mix. |
| Bluewater Works | Normal reliability; broad discipline mix. |
| Orion Industrial | Systematically weak contractor; +7 expected delay days before occurrence sampling. |
| Summit Projects | Normal reliability and final milestone responsibility. |

These names are fictional and do not refer to real organizations.

## Injected learnable patterns

The generator contains explicit, testable patterns—not random labels:

1. **Contractor reliability:** Orion Industrial receives a material delay
   increment. In the generated history its mean delay is about 12.05 days,
   versus about 4.6–4.7 days for other contractors.
2. **Discipline execution:** piping and E&I have higher execution variability
   than civil. Generated mean delays are about 10.14, 8.55, and 3.33 days,
   respectively.
3. **Seasonal weather:** weather-sensitive civil/piping work in the monsoon
   receives an additional delay signal.
4. **Procurement reality:** procurement-dependent work receives a late-delivery
   delay increment. The feature is planning-time information.
5. **Merge bias:** activities with more than one predecessor receive increasing
   delay pressure because several upstream chains must all be ready.
6. **Float erosion:** activities with less than eight days total float receive
   increasing cascade pressure.
7. **Complexity:** each step above complexity 1 adds execution variability.
8. **Cascading outcomes:** a fraction of predecessor delay is inherited into
   downstream actual finish. The target is never used to calculate live model
   inputs.
9. **Logical critical path:** Process A is slightly longer than peer areas,
   creating a real driving path while other areas retain a realistic float
   distribution.

All patterns are controlled by the central seed and severity/weak-contractor
parameters. They make model behavior inspectable; they are not claims about the
probability distribution of any real project.

