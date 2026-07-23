# Domain primer: schedule risk for software and ML reviewers

## What a deterministic schedule says—and omits

A CPM schedule is a network of activities, durations, relationships, calendars,
and constraints. Its finish date answers: “If every duration and relationship
behaves exactly as entered, when does the network finish?” It does not answer:
“How likely is that date?” A single deterministic date compresses procurement,
contractor, access, weather, productivity, and coordination uncertainty into
point estimates.

That distinction is the foundation of this project. Machine learning estimates
activity-level delay behavior. Monte Carlo samples that behavior. CPM
propagates each sample through the actual logic. ML without CPM would rank risk
but could not tell whether it moves the project finish; CPM without uncertainty
would keep returning one overconfident date.

## CPM mechanics

For each activity:

- **Early start (ES)** is the earliest time the network permits it to start.
- **Early finish (EF)** is ES plus duration.
- **Late finish (LF)** is the latest finish that does not delay the project.
- **Late start (LS)** is LF minus duration.
- **Total float** is `LS - ES` (equivalently `LF - EF`): how much the activity
  can move before the project finish moves.
- **Free float** is how much the activity can move before the early date of an
  immediate successor moves.

The forward pass moves in topological order. For a finish-start relationship,
the successor ES must be at least predecessor EF plus lag. Start-start uses
predecessor ES; finish-finish constrains successor EF. The backward pass moves
in reverse topological order and applies the inverse inequalities.

An activity is critical here when total float is effectively zero. A critical
path is not a label permanently attached to a work package. Different
activities can become critical when sampled delays consume float. The Monte
Carlo **criticality index** measures how often each activity is critical across
scenarios.

## Why float erodes

Float is shared network protection, not free time owned by one contractor.
Progress slippage, late engineering, access restrictions, late materials, and
out-of-sequence work consume it. Reporting systems can make this erosion hard
to see when logic is overridden, constraints replace relationships, or dates
are manually held.

Low float is therefore useful but not sufficient. An activity with 30 days
float and a 45-day material delay can still drive the finish. A zero-float
activity with a reliable contractor and modest duration may be less likely to
slip. The model combines the likelihood/magnitude of delay with network
position; Monte Carlo settles the finish effect.

## Merge bias

A merge activity can start only when every required predecessor condition is
satisfied. If five independent chains each have an 80% chance of being ready,
the chance that all five are ready is `0.8^5`, or 33%. Even if individual
durations are unbiased, the maximum of several uncertain predecessor finishes
tends to be later than their individual central estimates. This is merge bias.

Schedulers see it at mechanical completion, energization, subsystem turnover,
and commissioning: civil access, equipment, piping completion, power, controls,
and documentation must converge. The generator makes predecessor count a delay
driver, and the CPM network contains real merge points at discipline and final
handover boundaries.

## Why deterministic schedules underestimate finish dates

Three effects matter:

1. Delay distributions are asymmetric. Work can finish somewhat early but can
   finish very late.
2. Float absorbs some local delay, but not every delay and not indefinitely.
3. Merge points select the latest upstream arrival, not the average arrival.

The “most likely” duration for every activity is not the most likely project
duration. Sampling the network exposes the right-skewed finish distribution and
supports P50/P80/P90 decisions. P80 means 80% of simulated outcomes finish on or
before that date under the stated model—not an 80% contractual guarantee.

## What 19 years of project controls practice teaches

### Contractor behavior

Two contractors executing the same discipline rarely have identical planning
quality, supervision, productivity, turnover discipline, or recovery capacity.
The model uses contractor identity and historical contractor mean/rate features.
The synthetic generator includes one deliberately weaker contractor so this
effect is auditable.

### Procurement reality

“Purchase order placed” is not “available at site.” Engineering approval,
vendor documents, manufacture, inspection, shipping, customs, preservation, and
site acceptance all matter. `procurement_dependency` is known at planning time
and receives a synthetic delay signal. The mitigation action clears it only
under an explicit assumption that delivery is genuinely secured.

### Optimistic durations

Durations often reflect targets, commercial expectations, or a nominal crew,
not measured production rates plus uncertainty. `planned_duration`,
`crew_size`, discipline, calendar, complexity, and contractor profile help the
model identify combinations that historically slip.

### Weather and workface reality

Weather does not affect all work equally. A monsoon month matters more for
earthwork and external piping than for an indoor vendor-document activity. The
interaction of `weather_sensitive` and `execution_season` represents this.

### Progress reporting games

Percent complete can be subjective, front-loaded, or disconnected from
remaining duration. Actual dates can contain corrections and retrospective
knowledge. To keep the portfolio model defensible, actual start/finish and
future progress never enter the feature matrix. The current release uses
planned/status-time attributes and historical outcomes only.

### Logic quality

A prediction on a broken network is false precision. The product blocks cycles,
missing predecessors, duplicate IDs, disconnected islands, and multiple open
starts/finishes before CPM or ML. The Network Overview page exists so a planner
can confirm that WBS, float, critical path, timing, and data date were
understood.

## Mapping experience to features

| Field observation | Feature/model representation |
|---|---|
| Repeated contractor underperformance | contractor category + historical mean/rate |
| Complex tie-in/turnover | complexity score + predecessor count |
| Late materials | procurement dependency |
| Weather exposure | weather-sensitive × execution season |
| Work with no protection | total/free float + critical flag |
| Deep downstream work | network depth |
| Interface congestion | predecessor/successor counts |
| Crew recovery | crew size and mitigation duration curve |
| Discipline productivity differences | discipline category |
| Working-time intensity | calendar category |

The result remains a decision aid. A senior planner should challenge incorrect
logic, investigate top drivers, and use field evidence before adopting a
mitigation.

