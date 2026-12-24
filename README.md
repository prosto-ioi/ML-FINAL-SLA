# Early SLA-Breach and Resolution-Time Prediction for IT Service Desk Incidents

Machine Learning final project · Pirnazarov Adilbek, Sanjiyev Ilya · Supervisor: Adilet Yerkin

For every incident of an IT service desk the service predicts **the probability that it will miss its SLA**,
**the resolution time as an interval** (Q10–Q50–Q90 hours) and **the top-3 risk factors**. When the risk is
20% or higher it looks at who is on shift, how busy they are and how good they are in this ticket category,
re-scores the ticket with each candidate (what-if) and suggests an action: reassign, move to another team,
add a supporting agent, hand over to the next shift or escalate.

[Report (PDF)](docs/report.pdf) · [Presentation](docs/presentation.pdf)

![Web page of the service](docs/page.png)

## Results on the test period (last 20% of incidents, opened after 11 May 2016)

| | Stage 1 (at assignment) | Stage 2 (in progress) |
|---|---|---|
| M1 breach classifier (CatBoost), ROC-AUC | **0.853** (per-category baseline 0.691) | **0.909** (0.696) |
| M1 PR-AUC (base rate 0.274) | 0.677 | 0.822 |
| M2 quantile LightGBM, mean pinball loss (log h) | **0.347** (per-category 0.532) | **0.267** (0.532) |
| M2 median absolute error, hours | 18.9 (per-category 34.6) | 11.9 (36.9) |
| Q10–Q90 coverage (target 80%) | 74% | 74% |
| Risky test tickets with a risk-lowering action (replay) | 95% | 87% |

Skill levels (computed on the training period) hold on the test period: level 1 agents miss the SLA on
46% of tickets, level 5 agents on 3%. All numbers: `reports/metrics/*.json`, figures: `reports/figures/`.

## Repository

```
data/              group_map.csv, resolver_map.csv  - our 24 teams / 60 agents (78 groups, 234 resolvers)
                   resolver_skills.csv              - our skill table (cross-check only)
                   raw/                             - incident_event_log.csv (UCI dataset 498, CC BY 4.0)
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
  decision.py      candidates -> what-if -> ranking -> action; offline replay
  pipeline.py      prepare | train | workforce | replay | figures | all
  plots.py         report figures
  api/             FastAPI service (main.py, schemas.py) and its web page (static/index.html)
notebooks/         01_eda -> 02_data_pipeline -> 03_models -> 04_decision_layer -> 05_service_demo
tests/             27 tests on a small synthetic log (scripts/make_synthetic_log.py)
reports/           metrics/*.json and figures/*.png produced by the pipeline
models/            trained models and the workforce database (rebuilt by the pipeline)
docs/              report and presentation
Dockerfile         serving image
```

## Reproduce

Python 3.12 or 3.13 (results produced with 3.13; the pinned numpy needs 3.12+, so Python 3.11 will not install).

```bash
git clone https://github.com/prosto-ioi/ML-FINAL-SLA.git && cd ML-FINAL-SLA
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
# or with Anaconda:  conda create -n sla python=3.12 -y && conda activate sla
pip install -r requirements.txt && pip install -e .

python -m sla.pipeline all        # ~2 min on 2 CPU cores: data -> models -> workforce DB -> replay -> figures
pytest                            # 27 tests, synthetic data, ~30 s
```

On Windows with Anaconda: run `setup.bat` once, then `run_service.bat` (or the same tasks in VS Code: *Terminal > Run Task*).

The notebooks run the same pipeline step by step and must be run in order
(`jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb`).

## Service

```bash
uvicorn sla.api.main:app --port 8000          # page: http://localhost:8000, API docs: /docs
# or in Docker:
docker build -t sla-service . && docker run -p 8000:8000 sla-service
```

`GET /` is a simple page for the dispatcher (Russian and English). Enter a new incident (category, priority, agent, time)
and it answers two questions: is the deadline at risk, and should the incident be redirected and to whom. The time
interval and the reasons are below. Four real test tickets are one click away.

The short form is enough for a useful answer: on the test period stage 1 keeps ROC-AUC 0.843 with only category, priority,
agent, team and times (0.853 with all fields). Without an agent it drops to 0.68, so the page calls that estimate rough.

| Endpoint | Input | Output |
|---|---|---|
| `GET /health` | – | status, loaded models |
| `POST /predict` | ticket fields, stage 1 or 2 | breach probability, risk tier, Q10/Q50/Q90 hours, top-3 factors |
| `POST /recommend` | ticket fields, stage 1 or 2 | the prediction + ranked actions with the risk after each one |
| `GET /agents` | team, category, time (optional) | agents with team, skill level, shift, status, active tickets |
| `POST /agents/{id}/load` | `assigned` or `released` | updated load and status |
| `GET /model-info` | – | training date, features, test metrics of each stage |

`/recommend` answers in ~50 ms (median, notebook 05). Unknown categories, agents or teams are accepted:
the models treat them as unseen values and the decision layer escalates when nobody qualifies.

## Design decisions (one line each)

* **Time split by incident** – a random row split would put events of one ticket on both sides.
* **Stage tables keep 18,193 of 24,918 incidents** – the rest got their agent together with "Resolved"; there is no moment to predict at.
* **Stage 2 = one random update per ticket** – the service is called on every update, so this matches production.
* **Model and F1 threshold chosen on the last 15% of the training period** – the test period is scored once.
* **Quantiles of log(1 + hours)** – resolution time is heavy-tailed (median 22 h, mean 178 h).
* **High/Critical → two agents** – 98–99.5% of them miss the SLA whoever works on them; a business rule, not a prediction.
* **Hand-over only if the remaining work fits into one next shift** – a shift is 9 h and the median ticket 22 h, so the plain rule would fire on almost every ticket.
* **Raw log + our two maps** – this reproduces the teams and agents of our merged log exactly; the merged log also recounts reassignments (2,125 rows), which changes no test ROC-AUC, PR-AUC or pinball loss by more than 0.002.
* **Shifts, status and load are synthetic** – used only by the decision layer, never by model training.

## Limitations

What-if scoring is an association, not a causal effect; the replay reports predicted risk reductions.
15 of the 60 agents are virtual pools of rare resolvers, not persons; with real agents alone the replay finds a
risk-lowering action for 94% (stage 1) and 86% (stage 2) of risky tickets.
98% of incidents were opened in March–May 2016 and March has a much higher breach rate (60% vs 23%) –
`open_month` captures this drift (see the ablation in notebook 03). Q10–Q90 coverage is 74%, slightly below 80%.

Data: C. Amaral, M. Fantinato, S. Peres. *Incident management process enriched event log*, UCI Machine Learning Repository,
2018, https://doi.org/10.24432/C57S4H, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
