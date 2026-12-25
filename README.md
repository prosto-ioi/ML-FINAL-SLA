# Early SLA-Breach and Resolution-Time Prediction for IT Service Desk Incidents

Machine Learning final project · Pirnazarov Adilbek, Sanjiyev Ilya · Supervisor: Adilet Yerkin

For every incident of an IT service desk the service predicts **the probability that it will miss its SLA**,
**the resolution time as an interval** (Q10–Q50–Q90 hours) and **the top-3 risk factors**. When the risk is
20% or higher it looks at who is on shift, how busy they are and how good they are in this ticket category,
re-scores the ticket with each candidate (what-if) and suggests an action: reassign, move to another team,
add a supporting agent, hand over to the next shift or escalate.

[![CI](https://github.com/prosto-ioi/ML-FINAL-SLA/actions/workflows/ci.yml/badge.svg)](https://github.com/prosto-ioi/ML-FINAL-SLA/actions/workflows/ci.yml)
[Report (PDF)](docs/report.pdf) · [Presentation](docs/presentation.pdf)

![A new incident: free agents on the left, the two answers on the right](docs/page_check.png)

## Results on the test period (last 20% of incidents, opened after 11 May 2016)

| | Stage 1 (at assignment) | Stage 2 (in progress) |
|---|---|---|
| M1 breach classifier (CatBoost), ROC-AUC | **0.853** (per-category baseline 0.691) | **0.909** (0.696) |
| M1 PR-AUC (base rate 0.274) | 0.677 | 0.823 |
| M2 quantile LightGBM, mean pinball loss (log h) | **0.347** (per-category 0.532) | **0.268** (0.532) |
| M2 median absolute error, hours | 18.9 (per-category 34.6) | 11.6 (36.9) |
| Q10–Q90 coverage (target 80%) | 74% | 75% |
| Risky test tickets with a risk-lowering action (replay) | 95% | 82% |

Skill levels (computed on the training period) hold on the test period: agents of level 1 miss the SLA on 46% of tickets,
agents of level 5 on 3.5% (agent and category pairs with at least 10 training tickets).
95% intervals, simple rules, the time left after a warning and other checks are in notebook 06.
All numbers: `reports/metrics/*.json`, figures: `reports/figures/`.

## Repository

```
data/              incident_event_log_processed.csv - the event log the project reads (our teams and agents)
                   group_map.csv, resolver_map.csv  - 78 groups -> 24 teams, 234 resolvers -> 60 agents
                   changes_groups_and_resolvers.xlsx - every replaced value (in Russian)
                   resolver_skills.csv              - our skill table (cross-check only)
                   raw/                             - the source log (UCI dataset 498, CC BY 4.0) and what we changed in it
src/sla/
  config.py        every fixed number of the methodology (thresholds, m = 10, split, ...)
  data.py          cleaning: "?" -> NaN, 5 empty columns dropped, group/resolver maps, dates, order
  features.py      event log -> one row per incident and stage (past events only), time split, features
  encoders.py      frequency + cross-fitted target encoding
  models.py        M1 (baselines, logistic regression, LightGBM, CatBoost), M2 (baselines, LightGBM quantile)
  evaluate.py      ROC-AUC, PR-AUC, F1, calibration, risk tiers, pinball loss, coverage
  explain.py       SHAP: global importance, stability, top-3 factors per ticket
  skills.py        skill rate = (b + m*p_c)/(n + m) -> level 1..5
  workforce.py     SQLite workforce database (teams, agents, skills, shifts, status, load)
  incidents.py     incidents added on the web page (SQLite, data/app/, not in git)
  decision.py      candidates -> what-if -> ranking -> action; offline replay
  pipeline.py      prepare | train | workforce | replay | queue | lists | figures | all
  retrain.py       monthly retraining: closed incidents -> new models -> comparison -> MLflow -> service
  plots.py         report figures
  api/             FastAPI service (main.py, schemas.py) and its web interface:
                   static/index.html, style.css, js/ (one module per view, no build step)
notebooks/         01_eda -> 02_data_pipeline -> 03_models -> 04_decision_layer -> 05_service_demo -> 06_checks
tests/             40 tests on a small synthetic log (scripts/make_synthetic_log.py)
scripts/           make_synthetic_log.py, simulate_retraining.py (the monthly cycle on real data)
reports/           metrics/*.json and figures/*.png produced by the pipeline
models/            trained models, the workforce database, the demo queue and the lists of the form
                   (rebuilt by the pipeline)
docs/              report and presentation
Dockerfile         two images: the service (default) and retraining with MLflow
compose.yaml       service + MLflow + monthly retraining on one machine
.github/workflows/ CI: tests, then the real containers, on every push
run_service.sh     one-command start on macOS and Linux (setup.bat + run_service.bat on Windows)
```

## Reproduce

Python 3.12 or 3.13 (results produced with 3.13; the pinned numpy needs 3.12+, so Python 3.11 will not install).
Versions and random seeds are fixed. Only CatBoost depends on the processor: on another computer its ROC-AUC can differ by up to 0.003.

```bash
git clone https://github.com/prosto-ioi/ML-FINAL-SLA.git && cd ML-FINAL-SLA
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
# or with Anaconda:  conda create -n sla python=3.12 -y && conda activate sla
pip install -r requirements.txt && pip install -e .

python -m sla.pipeline all        # ~2 min on 2 CPU cores: data -> models -> workforce DB -> replay -> queue -> lists -> figures
pytest                            # 40 tests, synthetic data, ~1 min (the retraining tests need requirements-mlops.txt)
```

On macOS and Linux `./run_service.sh` installs everything on the first run and opens the page (`PORT=8010 ./run_service.sh` for
another port). On macOS LightGBM needs OpenMP; the script takes the copy that ships with scikit-learn, outside the script run
`brew install libomp`.

On Windows with Anaconda: run `setup.bat` once, then `run_service.bat` (or the same tasks in VS Code: *Terminal > Run Task*).

The notebooks run the same pipeline step by step and must be run in order
(`jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb`).

## Service

```bash
uvicorn sla.api.main:app --port 8000          # page: http://localhost:8000, API docs: /docs
# or in Docker:
docker build -t sla-service . && docker run -p 8000:8000 -v sla-incidents:/app/data/app sla-service
```

The volume keeps the incidents added on the page when the container is replaced.

`GET /` is the web interface in Russian and English. It opens on the check of a new incident: enter category, priority, agent and
time, and it answers two questions: is the deadline at risk, and should the incident be redirected and to whom. The time interval
and the reasons are below. The interval counts from the opening, so the hours that have already passed are cut off it.

The log is anonymised, so categories, symptoms or places are numbers without names. Each of these fields shows an example and opens
a list of values from the training period, the most frequent first. A category narrows the subcategories, a subcategory the symptoms;
a caller fills in their usual place (for a caller 96% of incidents come from one place). Other values can be typed too; for a category the models have never seen the page warns that the forecast
is very rough.

Fields that depend on each other cannot contradict: the team is one of the chosen agent's own teams (50 of 60 agents have one),
priority follows from impact and urgency as in the log, a new category or subcategory clears the values that never occur with it. Dates in
the future, an assignment before the opening and incidents older than 30 days are refused (99.9% of the log got an agent sooner).

The panel on the left shows all 60 agents: shift, working days, current load, skill in the chosen category, and whether they are at
work at that moment. Only free agents can be chosen; the service checks this as well.

A checked incident is added to the current ones and stays there after a restart. Its risk is recalculated as time passes. It can be
given to another agent, get a second agent, change state, be resolved and reopened; every step is kept in its history and changes
the load of the agents. The forecast made at the assignment (stage 1) stays in force for an hour or until the state or the agent
changes; then the stage 2 model takes over.

The short form is enough for a useful answer: on the test period stage 1 keeps ROC-AUC 0.843 with only category, priority,
agent, team and times (0.853 with all fields). A new ticket without an agent and a team
gets only 0.68, so the page calls that estimate rough until an agent is chosen (notebook 06).

| View | For whom | What it answers |
|---|---|---|
| Incidents | dispatcher | the two questions above for a new incident and for the current ones, with the agents who are free |
| Queue | dispatcher | the same for 40 incidents of one day, the riskiest first; a suggestion is confirmed or undone with one button |
| Agents | team lead | who is on shift, how busy they are, how good they are in a category |
| About the model | manager | what the service does at each risk level, test results, limitations |

The queue holds 40 random test incidents of 20 May 2016, a day with a typical breach rate (27%, as in the whole test period), each
at the moment of its last snapshot. "Show how it ended" reveals the outcome from the log, which the models never see. Confirming
a suggestion changes the load of the agents in the service and sends nothing to a ticketing system. The load lives in a copy of
the workforce database, so a restart brings back the original state plus the open incidents added on the page.

![Current incidents, the riskiest first](docs/page_current.png)

![The queue: incidents by risk and the decision for the selected one](docs/page_queue.png)

![What the service does with a forecast and how well it was tested](docs/page_model.png)

| Endpoint | Input | Output |
|---|---|---|
| `GET /health` | – | status, loaded models |
| `POST /predict` | ticket fields, stage 1 or 2 | breach probability, risk tier, Q10/Q50/Q90 hours, top-3 factors |
| `POST /recommend` | ticket fields, stage 1 or 2 | the prediction + ranked actions with the risk after each one |
| `GET /agents` | team, category, time (optional) | agents with team, skill level, shift, status, active tickets |
| `POST /agents/{id}/load` | `assigned` or `released` | updated load and status |
| `GET /model-info` | – | training date, features, test metrics of each stage |

The web interface also uses `GET /queue`, `GET /results`, `GET /form-lists` and `/incidents` (list, add, assign, change state); they serve only the page
and are not part of the API docs.

`/recommend` answers in less than 0.1 s (median, notebook 05). Unknown categories, agents or teams are accepted:
the models treat them as unseen values and the decision layer escalates when nobody qualifies.

## Monthly retraining

```bash
docker compose up --build -d      # service http://localhost:8000, MLflow http://localhost:5001, retraining once a month
```

1. **New data.** An incident is closed on the page with its outcome: resolved in time or late. The service keeps every step of it.
   Once a month the closed incidents become rows of the event log. Only those opened more than 30 days ago are used: among younger
   ones mostly the quick ones are closed, and the models would promise too much.
2. **Training.** The same pipeline runs on the old and the new data together, in a temporary folder. The newest 20% stay out of the
   training for the comparison, so a new incident first tests the models and teaches them in one of the later months.
3. **Comparison.** The new and the working models are scored on the same latest incidents, which neither has seen.
   The new ones go to work only if they rank the risk clearly better (ROC-AUC higher by 0.003 or more: two trainings on the same
   data differ by up to that much) and forecast the time at least as well (pinball loss).
4. **Registry.** Every version is stored in MLflow with its metrics; the alias `production` marks the one in use. The service reads
   the new files without a restart.

```bash
pip install -r requirements-mlops.txt            # without Docker
python -m sla.retrain                            # one run now; --force even with fewer than 500 new incidents
python -m sla.retrain --use 1                    # back to version 1
python scripts/simulate_retraining.py            # proof on real data, ~4 min
```

The simulation trains the working models on the incidents opened before 15 April 2016 and feeds the later ones to the service
as closed incidents. On the 3,582 latest incidents the retrained models are better (means of both stages,
`reports/metrics/retraining.json`):

| | Working models | Retrained |
|---|---|---|
| ROC-AUC | 0.857 | **0.880** |
| Brier score (lower is better) | 0.132 | **0.120** |
| Pinball loss of the time forecast (lower is better) | 0.346 | **0.305** |
| Q10–Q90 coverage (target 80%) | 64% | **75%** |

CI (GitHub Actions) runs the tests on Python 3.12 and 3.13 and starts the three containers on every push.

To serve more users, move the incidents and the load of the agents from SQLite to PostgreSQL first: every copy of the service
keeps the load in its own file, so two copies would disagree.

## Design decisions (one line each)

* **Time split by incident** – a random row split would put events of one ticket on both sides.
* **Stage tables keep 18,193 of 24,918 incidents** – 6,067 got their agent together with "Resolved" and 658 never got one; there is no moment to predict at.
* **Stage 2 = one random update per ticket** – the service is called on every update, so this matches production.
* **Model and F1 threshold chosen on the last 15% of the training period** – no choice is made on the test period.
* **Quantiles of log(1 + hours)** – resolution time is heavy-tailed (median 22 h, mean 178 h).
* **High/Critical → two agents** – 98–99.5% of them miss the SLA, so a forecast adds little; a business rule, not a prediction.
* **Hand-over only if the remaining work fits into one next shift** – a shift is 9 h and the median ticket 22 h, so the plain rule would fire on almost every ticket.
* **The project reads our processed log** – teams and agents are already merged in it and moves inside one team are not counted as reassignments; the source log stays in `data/raw/`, and training on it (on the same computer) changes no test ROC-AUC, PR-AUC or pinball loss by more than 0.002.
* **The tested model is the deployed model** – retraining does not refit on the last 20%, so its metrics describe what is in use.
* **A person marks the outcome** – the log has the result (`made_sla`) but not the SLA limits, they can only be estimated (notebook 06).
* **Models in a shared volume, not in the image** – a new version needs no new image, and the service works while MLflow is down.
* **Shifts are estimated from the hours of activity in the log, breaks and load are simulated** – used only by the decision layer,
  never by model training.

## Limitations

* **What-if scoring is an association, not a causal effect.** The replay reports predicted risk reductions. In the log itself tickets
  of a similar risk were late in 27% of cases with agents of level 4–5 and in 52% with agents of level 1–2 (notebook 06): a good sign,
  not a proof. Only an experiment can give one.
* **One season.** 98% of incidents were opened in March–May 2016 and March has a much higher breach rate (60% vs 23%). `open_month`
  captures this drift (ablation in notebooks 03 and 06). A part of it is bookkeeping: almost nothing was closed between 10 and 23 March.
* **`made_sla` changes when an incident is closed**, so M1 predicts a late closing and M2 the time to the solution.
* **Labels come late.** 2,014 training tickets were closed after the cut-off day. With only the labels known on that day ROC-AUC is
  0.837 and 0.897 instead of 0.853 and 0.909.
* **Q10–Q90 coverage is 74–75%**, below the target of 80%.
* **No real roster.** Shifts are estimated from the log, breaks and load are simulated. Rare names of the log are merged, so one
  agent can stand for several people.
* **There is no login.** The service is a demo for one desk; in a company it belongs behind the corporate sign-in.

Data: C. Amaral, M. Fantinato, S. Peres. *Incident management process enriched event log*, UCI Machine Learning Repository,
2018, https://doi.org/10.24432/C57S4H, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
