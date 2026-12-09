# ML Engineer Intern — Take-home assignment

**Deadline:** 3 days from the day you receive this.

**On using AI tools:** Use them. ChatGPT, Claude, Copilot, whatever you normally work with.
We use these tools daily and we expect you to. We are not testing whether you can write code
without help — we are interested in your engineering judgment. You may be asked to walk
through any part of your submission in the next interview round.

---

## Context

In production, a model like this does not run on a CSV. Sessions arrive continuously as a
stream, and each one needs a risk score quickly enough to act on. Training a model is the
first step of this assignment, not the whole of it.

## The data

You get **two files**.

### `sessions_train.csv` — labelled, for building the model

**15,368 rows, 25 columns.** Each row is one session:

| Column | What it is |
|---|---|
| `session_id` | Unique id for the session |
| `account_id` | The account the session belongs to |
| `event_ts` | When the session happened (ISO 8601, UTC) |
| `sensor_payload` | A JSON object of sensor readings — which sensors reported, and summary statistics for each |
| `granted_permissions` | Semicolon-separated list of permissions the app held |
| `client_ua` | Client/app identifier string, inconsistently formatted |
| 15 numeric columns | Timing, counts and ratios — e.g. `handshake_ms`, `retry_count`, `sensor_consistency`, `session_duration_s`, `process_count` |
| 3 categorical columns | `connection_type`, `os_family`, `app_build_channel` |
| `label` | **1** = confirmed suspicious · **0** = confirmed normal |

**About 4.2% of sessions are labelled 1** (646 of 15,368).

Two columns have missing values: `sensor_consistency` (~4%) and `battery_level` (~7%).

### `stream_sessions.csv` — unlabelled, for the pipeline to consume

**4,430 rows, same columns but no `label`** — because in production the label does not exist
at the moment a session is scored. That is the whole point of the model.

These are **different accounts** from the training file, ordered by `event_ts` as they would
really arrive. Replay this file to drive your pipeline.

**A few records in this file are malformed** — a truncated JSON payload, a missing timestamp,
text where a number should be. This is deliberate, and it is what the "must keep running"
requirement in Part 2 refers to. Real streams contain bad records; yours needs to survive
them. How you handle them is up to you, as long as the pipeline does not stop.

We hold the labels for these sessions, so we can check your scored output against them.

### A note on the columns

**Not every column is ready to use.** Four of them — `event_ts`, `sensor_payload`,
`granted_permissions` and `client_ua` — hold information a model cannot consume as-is. There
is real signal in them, and getting at it is part of the job.

The data is synthetic, but the structure reflects how sessions really arrive. Look at it
before you model it — the choices you make early will matter more than the algorithm you pick.

---

## Part 1 — Train a model

Using `sessions_train.csv`, build a model that identifies suspicious sessions, and evaluate
how well it would actually work on sessions it has never seen.

**We are not grading the model's accuracy.** A sensible baseline is enough. What we want to
see is how you get there — in particular, how you turn the raw columns into features a model
can use. Parsing the JSON payload, deriving something meaningful from the timestamp,
summarising the permission list, normalising the client string: this is the part of Part 1
we read closely.

Show that work in the code. A pipeline that feeds the four raw columns in untouched, or
simply drops them, is the weakest possible answer even if the resulting metric looks fine.

## Part 2 — Serve it as a stream

Build a pipeline that consumes sessions as a stream and produces a risk score for each one.

**The design is yours.** Kafka, Spark Structured Streaming, Flink, Redis, a queue plus a
worker, a plain HTTP service reading from a file-based stream — whatever you can justify.
We care about the reasoning behind your choice far more than which technology you pick. Use
something you can actually get running in the time available rather than the most impressive
thing on paper.

At minimum the pipeline should:

- Ingest sessions continuously by replaying `stream_sessions.csv`
- Load the trained model and score each session
- Emit or store the scored output
- Keep running when a bad record arrives — the stream file contains some, and one malformed
  session must not kill the pipeline
- Produce a scored output we can inspect: at minimum `session_id` and a risk score

## Part 3 — Make it runnable

**Include the trained model artifact in your repository.** We should not have to retrain
anything to run your pipeline.

Include a **Makefile**, and document how to use it. The targets are yours to name and
organise however you like — we are not looking for particular commands. What we need is to
get your pipeline running from your instructions alone, on a clean machine, without guessing.

So the README (Part 4) must include a short **"How to run"** section listing, in order, the
exact commands to go from a fresh checkout to a running pipeline — and what we should expect
to see when it works.

If a step cannot be automated (a service to start, a dependency to install by hand), say so
explicitly and give the exact commands for it.

### It must run on a machine that is not yours

We will run this on a different machine from the one you built it on. Assume nothing about
our setup beyond a shell, `make`, and a working internet connection.

That means:

- **Pin your dependencies** — a `requirements.txt` with versions, a lock file, an
  `environment.yml`, or a container. "It works with whatever you have installed" is not a
  submission we can run.
- **No absolute paths** from your own machine (`/Users/you/...`, `C:\Users\...`). Use paths
  relative to the project.
- **No hard-coded hostnames, ports or credentials** that only exist on your setup. If
  something must be configured, read it from an environment variable and document the default.
- **Say which Python version** (or runtime) you built against, and anything else we need
  installed beforehand — Docker, a JDK, a database.

Docker or docker-compose is a perfectly good way to solve this, and so is a plain virtualenv
with pinned versions. Either is fine. What matters is that we can reproduce your environment
from what you give us.

**Before you submit, test this.** A fresh clone into a new directory, ideally on a different
machine or in a clean container, following your own README from the top. This catches the
"works on my laptop" failures that are otherwise invisible to you.

## Part 4 — Document it

A **README.md** in the repository covering:

**How to run it**
- The exact commands, in order, from fresh checkout to running pipeline
- What we should expect to see when it is working
- The runtime version you built against, and any prerequisites we must install first
- Anything that cannot be automated, and the exact commands for it

**The model**
- What you did to the raw columns, and why
- How you evaluated it, and **why you chose that evaluation**
- What performance you would expect on new, unseen data
- What you are **least confident about** in your own result

**The pipeline**
- Your architecture, and a diagram if it helps (ASCII is fine)
- **Why you chose this design** — what you traded away, and what you would choose instead
  with more time or at 100x the volume
- How the model artifact gets from training into the running pipeline
- How it behaves under failure: a malformed record, a model that will not load, a consumer
  that falls behind
- What you would need to add before this could run in production

Keep it readable. Length is not the point.

---

## What to submit

A link to a **public GitHub repository** containing your code, the **trained model
artifact**, the Makefile, and the README.

GitHub specifically, and public — not a zip, and not a private repo or an invite.

Commit as you work rather than pushing everything in one go at the end — we read the history,
and it helps us see how you approached the problem.

## What we care about

This is an engineering assignment. Most of our attention goes to **Part 2 and Part 3** —
the pipeline and whether we can run it.

- That your design is deliberate, and you can explain the trade-offs
- That it keeps running when something goes wrong
- That we can run it on our own machines, from your instructions
- That your feature engineering is deliberate, not an afterthought

**We are not grading model quality.** A plain logistic regression with well-engineered
features and a solid pipeline around it beats a finely tuned model served badly. If you find
yourself tuning hyperparameters, stop and spend that time on Part 2 instead.

## If something is unclear

Make a reasonable assumption, state it in the README, and keep going. Deciding under
ambiguity is part of the work.
