# The event log

**Source (this folder, unchanged):** `incident_event_log.csv` - 141,712 events, 36 columns, ~46 MB. C. Amaral, M. Fantinato,
S. Peres. *Incident management process enriched event log*. UCI Machine Learning Repository, 2018.
https://doi.org/10.24432/C57S4H - licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**What the project reads:** `../incident_event_log_processed.csv` - our processed copy with the same rows and columns.
Changed columns:

| Column | Change |
|---|---|
| `assignment_group` | 78 groups to 24 teams, small groups are pooled into Team 24 |
| `assigned_to` | 234 resolvers to 60 agents: the 45 busiest stay, 189 rare ones are pooled into 15 virtual agents |
| `reassignment_count` | lower in 388 incidents, mostly because moves inside one team are not counted |
| `sys_created_by` | 185 people to 10 names (`sys 10`...); `sys 234` stands for the 176 less active ones |
| `sys_updated_by` | the same people have the same names as in `sys_created_by` |
| `resolved_by` | the same agents as in `assigned_to` |

The last three columns are not used by the models. Every replaced value: `../changes_groups_and_resolvers.xlsx` (in Russian);
the maps the code uses: `../group_map.csv`, `../resolver_map.csv`.

The code also accepts the source file: `SLA_RAW_LOG=data/raw/incident_event_log.csv python -m sla.pipeline all` applies the two maps itself.
