# BACADAS Code Workflow Guide

This document explains how the project works from start to finish, in plain language.

## 1) What This Project Is

BACADAS stands for **Blockchain-Based Adaptive Cloud Data Auditing System**.

The simulation compares two auditing strategies:

- **BACADAS (adaptive)**: changes audit frequency based on dynamic risk.
- **Traditional (uniform)**: audits every user every 6 hours, no risk adaptation.

The project simulates cloud users, scores their risk, schedules audits, verifies data integrity with PDP, logs BACADAS audits on a blockchain structure, and prints a final comparison report.

## 2) High-Level Architecture

Main modules and responsibilities:

- `simulation/`: Creates synthetic users and injects attack-like events.
- `risk_engine/`: 4-stage risk pipeline (feature engineering, linear score, anomaly score, score fusion).
- `scheduler/`: Dynamic thresholds + adaptive priority queue scheduler.
- `pdp/`: Proof of Data Possession setup/challenge/verification.
- `blockchain/`: Hash chain + Merkle tree + chaincode validation for tamper-evident logs.
- `report/`: Prints final BACADAS vs Traditional metrics.
- `main.py`: Orchestrates everything.

## 3) Execution Flow (End-to-End)

The main entry point is `main.py`.

### Step A: Parse run mode

`parse_args()` supports:

- `--fast`: 100 users, 48 ticks.
- `--full`: 1000 users, 288 ticks.
- `--tamper`: full run + heavier tamper test.

### Step B: Initialize simulation state

Inside `run_simulation(...)`:

1. Generate users (`generate_users`) with role-based behavior and 8% insider threats.
2. Setup PDP data (`setup_all_users`) for each user file (blocks + authenticators).
3. Run initial risk pipeline (`run_full_pipeline`) to compute `composite_score`.
4. Calibrate dynamic thresholds (`calibrate_thresholds`) and initialize adaptive scheduler.
5. Initialize blockchain (`Blockchain`) for BACADAS audit logs.
6. Initialize traditional auditor (`TraditionalAuditor`) with fixed 360-minute cycle.
7. Schedule anomaly injections (`EventInjector`) for insider users.

### Step C: Main loop (every tick = 15 minutes)

For each tick:

1. Inject anomaly events if scheduled this tick.
2. Re-run risk pipeline when needed (on injection or every 5 ticks).
3. Recalibrate thresholds (`theta_L`, `theta_H`) from score distribution.
4. Update each user's tier in scheduler.
5. Pop due users from priority queue and run BACADAS PDP audits.
6. Log BACADAS audits to blockchain (chaincode-validated write).
7. If due, run traditional auditor over **all users**.
8. Print live progress periodically.

### Step D: Post-loop analytics

After simulation:

1. Finalize pending blockchain block(s).
2. Compute overhead, detection, latency, false positive, and tier metrics.
3. Verify hash chain and Merkle consistency.
4. Run tamper tests by mutating entries and checking detection.
5. Print rich comparison report.

## 4) The Core Algorithmic Pipeline

### 4.1 User Generation (`simulation/user_generator.py`)

Users are synthesized with realistic profile distributions:

- Roles: Admin / Employee / Guest.
- Behavioral fields: modification count, access count, failed logins, unusual access, session duration, geo anomaly, etc.
- Insider threats are amplified to exhibit more suspicious patterns.

Snippet:

```python
roles = rng.choice(roles_list, size=num_users, p=role_probs)
num_threats = int(round(num_users * INSIDER_THREAT_RATIO))
threat_indices = rng.choice(num_users, size=num_threats, replace=False)
is_insider[threat_indices] = True
```

### 4.2 Risk Engine (4 stages)

Implemented in `risk_engine/` and orchestrated by `run_full_pipeline(...)`.

#### Stage 1: Feature Engineering

- `phi_sm`: sensitivity-modification interaction.
- `phi_vel`: modification/access velocity.
- `phi_auth`: authentication risk.

Snippet:

```python
result["phi_sm"] = compute_phi_sm(result["data_sensitivity"], result["modification_count"])
result["phi_vel"] = compute_phi_vel(result["modification_count"], result["access_count"])
result["phi_auth"] = compute_phi_auth(result["failed_logins"], result["unusual_access"], result["geo_anomaly"])
```

#### Stage 2: Weighted Linear Risk

Linear weighted score from normalized features + interaction bonuses.

Snippet:

```python
r_base = base_features @ W_BASE
r_interaction = (
    DELTA_AUTH * df["phi_auth"].values
    + DELTA_SM * df["phi_sm"].values
    + DELTA_VEL * df["phi_vel"].values
)
r_lin = np.clip(r_base + r_interaction, 0.0, 1.0)
```

#### Stage 3: Isolation Forest Anomaly Score

Trains/uses an Isolation Forest on 5 continuous behavior features, then normalizes anomaly score to [0, 1].

Snippet:

```python
model = IsolationForest(n_estimators=200, contamination=0.10, random_state=random_state)
model.fit(X)
s_if = model.score_samples(X)
r_anom = (neg_s - neg_s.min()) / (neg_s.max() - neg_s.min() + EPSILON)
```

#### Stage 4: Composite Fusion

Final risk score:

- `composite_score = clip(0.70 * r_lin + 0.30 * r_anom, 0, 1)`

Snippet:

```python
R = np.clip(ALPHA * r_lin.values + BETA * r_anom.values, 0.0, 1.0)
```

### 4.3 Adaptive Scheduler (`scheduler/priority_queue.py`)

The scheduler uses a min-heap (`heapq`) keyed by `next_audit_time`.

Key behavior:

1. Dynamic thresholds per tick:
   - `theta_L = clip(p50(scores), 0.15, 0.45)`
   - `theta_H = clip(p80(scores), 0.50, 0.85)`
2. Tier assignment:
   - LOW `< theta_L` -> audit every 1440 min.
   - MEDIUM `< theta_H` -> every 360 min.
   - HIGH otherwise -> every 30 min.
3. Tier changes trigger re-scheduling in heap.
4. Due users are popped and audited, then reinserted.

Snippet:

```python
if next_time > current_time:
    break
heapq.heappop(self.heap)
due_users.append(uid)
entry.next_audit = current_time + entry.interval
heapq.heappush(self.heap, (entry.next_audit, uid))
```

### 4.4 PDP Audit (`pdp/`)

PDP is simulated in 3 phases:

1. **Setup**: each user file gets 100 blocks and HMAC authenticators.
2. **Challenge**: random subset of block indices + coefficients.
3. **Verification**: auditor recomputes expected proof and compares.

In insider users, `audit_user(...)` intentionally injects occasional tamper behavior (~20% chance per audit), so PDP can fail and represent detection.

Snippet:

```python
challenge = generate_challenge(num_blocks=len(file_data.blocks), rng=rng)
mu, sigma = compute_proof(file_data, challenge)
passed = verify_proof(file_data, challenge, mu, sigma)
```

### 4.5 Blockchain Logging (`blockchain/`)

BACADAS audit results are stored in an append-only structure:

- **Hash chain**: each entry stores `prev_hash` + its own `entry_hash`.
- **Merkle tree per block**: entries grouped into blocks (default size 10), with Merkle root.
- **Chaincode rules** before write:
  - caller must be authorized,
  - `prev_hash` must match last entry hash,
  - recomputed entry hash must match.

Snippet:

```python
if caller not in self.authorized_schedulers:
    raise ChaincodeRejection(...)
if entry.prev_hash != expected_prev:
    raise ChaincodeRejection(...)
if recomputed != entry.entry_hash:
    raise ChaincodeRejection(...)
```

This makes tampering detectable. The tamper test in `main.py` mutates fields (`audit_result` / `risk_tier`) and verifies chain break detection.

### 4.6 Traditional Baseline (`simulation/traditional_auditor.py`)

The traditional strategy does not use risk tiers:

- Every 360 minutes, audit all users.
- Same PDP audit logic for fairness.
- Logs to simple list (centralized, non-blockchain).

This baseline is used to compute efficiency and detection comparisons.

## 5) Pseudocode of Main Loop

```text
for each tick:
  inject anomalies if scheduled
  if injection happened or periodic refresh:
    recompute risk scores via 4-stage pipeline
  recalibrate thresholds from population scores
  update user tiers in scheduler
  due_users = pop due audits from min-heap
  for each due user:
    run PDP audit
    append result to BACADAS log + blockchain
  if traditional cycle due:
    audit all users with traditional auditor
```

## 6) Important Data Structures to Know

- `DataFrame df_scored`: active population with all feature and score columns.
- `scores_dict`: `user_id -> composite_score` map each tick.
- `AdaptiveScheduler.user_entries`: per-user current tier, interval, and next audit.
- `Blockchain.chain`: flat ordered list of all audit entries.
- `Blockchain.blocks`: finalized blocks with Merkle roots.
- `TraditionalAuditor.records`: centralized baseline records.

## 7) Why This Design Works

- The risk engine combines interpretable features (linear model) with anomaly detection (Isolation Forest).
- Thresholds are dynamic, so tiers adapt to current population behavior.
- Priority queue ensures fast due-audit retrieval.
- PDP gives cryptographic-style integrity checks for audited data.
- Blockchain-style logging gives tamper evidence and auditability.
- Traditional baseline enables objective comparison of overhead and detection speed.

## 8) How to Run

From project root:

```bash
python main.py --fast
python main.py --full
python main.py --tamper
```

## 9) Beginner Mental Model

Think of BACADAS as a loop with 3 repeating decisions:

1. **How risky is each user right now?** -> risk engine.
2. **How often should that user be audited?** -> adaptive scheduler.
3. **Was the user data intact when checked?** -> PDP, then write immutable-style log.

Over time, risky users are audited much more frequently, low-risk users less frequently, and all key actions are verifiable in the blockchain ledger.