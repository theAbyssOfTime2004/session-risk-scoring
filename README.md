# Session risk scoring

A model that gives every app session a risk score, and a streaming pipeline that
scores `stream_sessions.csv` as if the sessions were arriving live.

- **Model:** two logistic regressions on engineered features, including features
  that compare a session with its own account's earlier sessions.
- **Pipeline:** Redis Streams with a scorer worker, all in Docker. Bad records are
  flagged or dead-lettered, and the pipeline never stops on them.

## How to run it

**Prerequisites:** Docker with Compose v2 (Docker Desktop, OrbStack or Docker
Engine), `make`, `git`, and internet access for the first build. Docker must be
running before you start. On Windows, use WSL or Git Bash.

You do not need Python on the host. Everything runs in `python:3.12.16-slim-bookworm`,
with Redis `7.4.12`, and every Python package is pinned in `requirements.txt`.
The trained model is committed in `models/`, so nothing is retrained.

```bash
git clone https://github.com/theAbyssOfTime2004/session-risk-scoring.git && cd session-risk-scoring
make run
```

`make run` does the following, in order:
1. Builds the image. The first build takes about 1–2 minutes.
2. Starts from a clean state.
3. Starts Redis and the scorer.
4. Replays the 4,430 stream sessions at 200 per second, which takes about 25 s.
5. Waits until every session is scored, then prints a summary.

When it works, the end of the output looks like this:

```
input rows:        4430
scored sessions:   4430  (duplicates from redelivery dropped: 0)
dead-lettered:     0
decisions:         pass=4152, alert=220, review=58
review reasons:    unreliable_input=6, unusual_for_account=52
accounts with alerts: 14; accounts with an unusual_for_account review: 24
with field issues: 8
end-to-end latency ms: p50=8.7 p95=12.7 p99=24.6

wrote /app/output/scored.csv
```

The scored output is **`output/scored.csv`**, with one row per session:

| column | meaning |
|---|---|
| `session_id`, `account_id`, `event_ts` | from the input |
| `risk_score` | tier-1 probability that the session is suspicious (0–1) |
| `decision` | `alert`, `review` or `pass` |
| `reason` | `risk` (alert), `unusual_for_account` (tier 2) or `unreliable_input` (key field broken) |
| `top_reasons` | for alerts and reviews: the (up to) 3 features that pushed the score up most, in plain words |
| `review_score` | tier-2 score (only used for sessions in normal-looking accounts) |
| `account_prior_sessions`, `account_prior_mean_score` | how much history the account had when this session was scored |
| `issues` | fields that could not be parsed, e.g. `bad_sensor_payload` |
| `latency_ms`, `scored_at` | time from replay to score |

**Other targets** (`make help` lists them all):

| target | what it does |
|---|---|
| `make logs` / `make status` | follow the scorer, or show stream length and consumer lag |
| `make report` | rewrite `output/scored.csv` from what has been scored so far |
| `make down` / `make clean` | stop; `clean` also deletes the stream, account state and output |
| `make test` | 12 unit tests (in Docker) |
| `make train` | retrain both tiers and rewrite `models/` and `reports/evaluation.md` (a few minutes, optional) |

**Settings** are environment variables with working defaults. For example,
`REPLAY_RATE=0 make run` replays as fast as possible. The other settings are
`REPLAY_RATE` (200), `BATCH_SIZE` (64), `CLAIM_IDLE_MS` (30000) and `MODEL_PATH`,
all listed in `src/sessionrisk/config.py`. Redis is not published on a host
port, so nothing clashes with services already on your machine.

**Notebook (optional):** `notebooks/eda_and_feature_rationale.ipynb` holds the
analysis behind every decision below. Its comments are in Vietnamese; the code
and numbers read on their own. The exact command to re-run it is in its first
cell.

---

## The model

### Two facts about the data that drive everything

1. **The stream contains only new accounts.** The training file has 140 accounts
   and the stream has 40, with no overlap. So the real question is how well the
   model works on accounts it has never seen.
2. **Suspicious sessions are concentrated.** Six accounts hold 583 of the 646
   suspicious sessions (90%), and most of their sessions are suspicious. The other
   63 are **isolated cases**: one suspicious session inside an otherwise normal
   account.

Because of fact 2, any column that is roughly constant within an account lets a
model recognise *those six accounts* instead of learning *suspicious behaviour*.
That works on a random split and fails on new accounts. Every feature decision
below was checked against this trap.

### What I did to the raw columns (`src/sessionrisk/features.py`)

| raw column | features | why |
|---|---|---|
| `sensor_payload` (JSON) | which of the 8 sensors reported; per-sensor variance; sensor count; sample counts; mean / min / max variance | Suspicious sessions report fewer sensors and much **flatter readings**, as from an emulated or static device. This is the strongest of the four columns: removing it costs 0.044 PR-AUC. |
| `granted_permissions` | one flag per permission (10), count, "has any location permission" | The suspicious rate rises steadily with the number of permissions, from 0.8% with 1 to 23% with 9. |
| `client_ua` (3 formats) | parsed into format, version, OS and channel | The version is **not used**: every account uses exactly one version, so it identifies accounts. Adding it looks better on a random split and worse on new accounts (−0.018). The OS and channel always match the `os_family` / `app_build_channel` columns, so they add nothing; an unparseable string is reported in `issues`. |
| `event_ts` | UTC hour, night flag, day of week (tested); ordering and velocity for account history (used) | The hour effect exists only *between* accounts, not within them (−0.010 when added). `hour_of_day` disagrees with `event_ts` on 96% of rows, so it is dropped. |
| numeric columns | as-is, median-imputed, with "was missing" flags | `handshake_ms`, `sensor_consistency` and `retry_count` carry most of the signal. |
| `noise_a/b/c` | dropped | `noise_a` tracks the account, not the session (−0.006 when added). |

Every parser handles one record at a time and **never raises**. A broken field
becomes NaN, and the problem is recorded in `issues`. Training and the stream
use the same code.

Together, the four raw columns add **+0.057 PR-AUC** over using only the plain
numeric and categorical columns (0.846 → 0.902).

### Account history and two tiers (`history.py`, `model.py`)

A model that looks at one session at a time compares it with *everyone*. Isolated
cases look normal compared with everyone, but they can look unusual **compared
with their own account**. A blood pressure of 135 is normal for the population
but alarming for someone who is always at 110.

- **History features:** for each session, using only the account's **earlier**
  sessions:
  - how far today's value is from the account's usual value (`dev_*`);
  - what the account usually looks like (`ctx_*`);
  - time since the previous session, and the number of sessions in the last 24 hours.
- **Tier 1:** a logistic regression on all features, trained on all accounts.
  It raises an **alert** above its threshold.
- **Tier 2:** the same features, but trained **only on normal accounts**, so the
  six bad accounts cannot dominate it. It looks only at sessions that tier 1 did
  not alert on, in accounts whose earlier sessions looked normal (average tier-1
  score below 0.2). It sends its top **~1% of sessions to review**.

**Every alert and review says why.** Because the model is a logistic regression,
its score is a sum of one contribution per feature (coefficient × value, measured
against an average training session), so the explanation is exact, not an
approximation. The scorer writes the top 3 into `top_reasons`, for example:

```
h_003645  review  unusual_for_account   (risk_score 0.30, below the alert threshold)
  - sensor_consistency 7.3 std below this account's usual (0.748 vs 0.99)
  - payload_var_light low (0.714)
  - 86 earlier sessions on this account
```

0.748 is an ordinary value across all sessions (the median is 0.76), but this
account is almost always at 0.99, so for this account it is a large drop. A
reviewer sees immediately what to check. A test checks that the contributions add
up to the model's score.

Logistic regression was chosen because its assumptions hold here: the strong
features are monotone, and adding splines makes it worse. It is also easy to
explain. Gradient boosting and XGBoost tied or lost on new accounts, and caught
fewer isolated cases. IsolationForest (no labels) reached a PR-AUC of only about
0.3.

### How I evaluated it, and why

- **Grouped cross-validation by `account_id`** (5 folds): no account is ever in
  both train and test, which matches the stream. A random split would report
  0.923 instead of 0.902, because it lets the model recognise accounts.
- **Repeated over 5 seeds**, comparing each change seed by seed. With only six bad
  accounts, which fold they land in moves the score a lot. A change counts only
  if it wins in (almost) every seed.
- **PR-AUC**, because only 4.2% of sessions are suspicious: predicting "normal"
  every time already gets 95.8% accuracy.
- **Results reported per segment** (the six bad accounts vs isolated cases), since
  the overall number is mostly about the six.
- **Fair comparison for tier 2:** more alerts always catch more cases. So the
  two-tier system is compared with the old model at **the same number of flagged
  sessions**.
- **Robustness checks on partitions the design was not chosen with**, because the
  design and thresholds were picked on the main CV and could flatter it:
  - *leave one bad account out*: each of the six bad accounts is held out in turn;
  - *time split*: train only on sessions before a cut-off, evaluate only the
    later sessions of held-out accounts (the future of new accounts).

### Results

Mean over 5 seeds, out of fold. Full tables are in `reports/evaluation.md`.

| | flagged | correct | precision | isolated caught | bad-account sessions caught |
|---|---|---|---|---|---|
| one model, no history | 785 | 575 | 0.73 | 16 / 63 | 559 / 583 |
| **two tiers + history** | 785 | **595** | **0.76** | **31 / 63** | **564 / 583** |

- Tier 1 PR-AUC: **0.948**, against 0.902 without history (better in 5/5 seeds).
- At the same number of flags, the two tiers **catch twice as many isolated
  cases**, with higher precision. This holds in every seed (29–33 vs 14–18).

**Robustness checks** (thresholds frozen; same number of flags as the old model):

| check | isolated caught: two tiers vs one model | other findings |
|---|---|---|
| leave one bad account out | **31 vs 17** of 63 | the router never sent an unseen bad account to tier 2; 93–99% of each unseen bad account still caught |
| time split, train on first 50% / 60% / 70% | **9.4 vs 4.8**, **11.2 vs 6.0**, **10.0 vs 5.2** (better in 5/5 seeds each) | tier 1 PR-AUC 0.94–0.95 vs 0.89–0.90 on the later sessions |

The gain holds on both. Catch rates are lower in the time split (26–45% of the
later isolated cases, vs 49% in the main CV), probably because the models see
less data.

### What to expect on new data

- **Accounts like the six bad ones:** about 97% of their suspicious sessions are
  flagged. Overall, about 9 in 10 alerts are correct (tier-1 precision 0.92,
  recall 0.90).
- **Isolated cases in normal accounts:** about half are caught, mostly by tier 2.
  Only about 13% of tier-2 reviews are real cases. That is the price of looking
  for 63 needles in 14,700 sessions, and the reason tier 2 sends sessions to a
  cheap **review** instead of an alert.
- **On the stream:** tier 1 raises 220 alerts, almost all in two accounts
  (`acct_0017`, `acct_0050`). Tier 2 sends 52 sessions to review, spread over 24
  accounts. Compared with other sessions in normal-looking accounts, they have lower
  `sensor_consistency` (median 0.55 vs 0.79), more retries (2 vs 1) and flatter
  sensors. The stream has no labels for me, so I cannot tell how many of these are
  right.

### What I am least confident about

1. **Everything rests on 6 bad accounts and 63 isolated cases.** The ± ranges come
   from reshuffling the same 140 accounts. A new kind of attacker may look nothing
   like these six.
2. **The isolated-case result rests on very few examples.** It holds across seeds,
   when each bad account is held out, and on later sessions, but these checks reuse
   the same 63 cases (only 22–36 of them in the later periods). They show the gain
   is not luck of one fold layout; they are not independent evidence.
3. **The `ctx_*` features partly learn "this account behaves like a bad account".**
   This is legitimate, because it uses only the account's own past behaviour,
   never its identity. But it means tier 1 needs about 5 sessions before it knows
   an account well.
4. **Thresholds are my choice, not a business decision:** best F1 for alerts, and
   a 1% review budget for tier 2.

---

## The pipeline

```
 stream_sessions.csv
        │  producer (replay.py): one message per row, in file order, REPLAY_RATE/s
        ▼
 ┌──────────────────────── Redis ──────────────────────────────┐
 │  stream "sessions"   consumer group "scorers"               │
 │  hash   "sessions:account_state"   (history per account)    │
 │  stream "sessions:dead"            (unreadable messages)    │
 └─────────────────────────────────────────────────────────────┘
        │  XREADGROUP, batches of ≤ 64
        ▼
 scorer (scorer.py)
   1. decode the message      → unreadable? → dead letter
   2. parse features          (never raises; broken fields → NaN + issue)
   3. read account states → tier 1 → routing → tier 2
   4. write results           → output/scored-<consumer>.jsonl
   5. ONE Redis transaction:  save account states + XACK
        │
        ▼
 report.py → output/scored.csv (deduplicated by session_id) + summary
```

### Why this design

- **Redis Streams** is the smallest option that is still a real stream. It has
  consumer groups, acknowledgements, a pending list for crashed consumers and
  measurable lag. It starts in about a second, in one small container.
  - Kafka gives durable partitions and scale, but needs heavy setup for 4,430 rows.
  - A plain queue or an HTTP service would not show acknowledgements, redelivery
    or lag.
- **Docker Compose** makes it run the same on any machine.
- **What I traded away:**
  - Redis keeps the stream in memory (with an append-only file), on one node.
  - The scorer is **stateful**: it keeps history per account. A session must see
    its account's earlier sessions, so the scorer runs as **one consumer**.
  - Two scorers could otherwise score the same account at the same time.
- **At 100x the volume:** I would move to Kafka **partitioned by `account_id`**.
  Each scorer would own some partitions, so each account is always handled by one
  scorer, in order. The account state would live in that scorer's partition (for
  example Kafka Streams or Flink keyed state), and results would go to a database
  keyed by `session_id`. The scoring code (`features.py`, `history.py`,
  `model.score_frame`) would not change.

### How the model gets into the pipeline

1. `make train` writes `models/model.joblib`, which holds:
   - both fitted pipelines, the thresholds and the history scale floor;
   - the feature list and the scikit-learn version.

   It also writes `models/model.metrics.json`.
2. The file is committed and baked into the image. Compose also mounts `./models`
   read-only, so a retrained model is picked up by restarting the scorer.
3. At startup the scorer refuses an artifact that was built with a different
   scikit-learn version or feature list.
4. Training and serving share one code path, `score_frame`. A test checks that
   scoring the stream session by session gives the same scores as computing the
   features over a whole file at training time.

### Behaviour under failure

| situation | what happens |
|---|---|
| **Broken field** (truncated JSON, empty timestamp, `"N/A"` or `"-"` in a number) | The field becomes NaN and is listed in `issues`, and the session is still scored. If a key field such as `handshake_ms`, `retry_count` or the sensors is missing, the imputed value looks "normal". So the decision becomes **review** (`unreliable_input`) instead of a silent pass. The stream has 8 such records, and all 8 are scored. |
| **Unreadable message** (not JSON, no `session_id`) | It goes to the dead-letter stream and file with the error and raw payload. The loop continues. |
| **Unexpected error in a batch** | The batch is retried record by record, so only the bad record is dead-lettered. |
| **Model will not load** | The scorer exits with code 2 **before** joining the consumer group. Messages wait in Redis, and Compose retries 3 times. |
| **Scorer crashes mid-batch** | Nothing is acknowledged, so the messages stay pending and are re-read on restart. Account state is saved **in the same transaction as the ack**, so a session is never counted twice in its account's history. I tested this by killing the scorer with SIGKILL mid-replay and restarting it. The output was identical to a clean run. |
| **Scorer falls behind** | Messages queue in Redis, nothing is dropped, and `make status` shows the lag. Abandoned messages from a dead consumer are claimed (`XAUTOCLAIM`) after 30 s. |
| **Same session output twice** | Delivery is at-least-once, so this can happen. `report.py` keeps one row per `session_id`. |

To try the crash yourself, run `make up`, then `make replay` in a second terminal.
Partway through, run `docker compose kill scorer`, then `docker compose start scorer`,
then `make wait`.

### Before production

1. **Partitioning by account** (see above), so the scorer can scale out.
2. **Durability:** a replicated broker. Write scores to a database with upsert by
   `session_id`, not to files.
3. **Monitoring and alerts:** lag, dead-letter rate, `unreliable_input` rate,
   alert and review rates, and drift of features and scores against training.
4. **Feedback loop:** join confirmed labels to scores by `session_id` and model
   version, measure real precision and recall per tier, and set the thresholds
   with the business (cost of a miss vs cost of a review).
5. **Model release:** a model registry, checksums before loading (a joblib file is
   a pickle), and shadow scoring before switching.
6. **Account state hygiene:** expire inactive accounts, and version the state
   format.
7. **Security:** Redis authentication and TLS, with secrets from a secret store.

---

## Assumptions

- The stream file's order is arrival order. Account history follows that order.
  A session with no timestamp still updates the history, but has no velocity
  features.
- A session with a broken field should still get a score, not be dropped. Only a
  message that cannot be read at all is dead-lettered.
- `review` means a cheaper check than `alert` (for example a step-up check or an
  analyst queue). The 1% review budget is my choice.
- `risk_score` is the tier-1 probability. Its calibration has not been checked.

## Project layout

```
src/sessionrisk/
  features.py   raw record -> features (shared by training and serving)
  history.py    per-account running state -> history features
  model.py      pipelines, two-tier scoring (score_frame), explanations, artifact I/O
  train.py      grouped CV, experiments, thresholds, final fit, reports/evaluation.md
  replay.py     producer: replays the CSV into Redis
  scorer.py     consumer: scores the stream, dead letters, account state
  report.py     collects output/scored.csv and prints the summary
  config.py     settings from environment variables
models/         model.joblib (committed) + model.metrics.json
reports/        evaluation.md, written by training
notebooks/      analysis behind each decision
tests/          unit tests (make test)
data/           the two assignment files
```

## Use of AI tools

I used an AI coding assistant (Claude) throughout: for exploring the data,
writing code and tests, and drafting this README. The decisions are mine:
- grouping by account;
- dropping the account-identifying columns;
- the two-tier design and its fair comparison;
- the transactional state update.

I checked every number here against the code's output, and I can walk through
any part of it.
