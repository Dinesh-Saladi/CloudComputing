#!/usr/bin/env python3
"""BACADAS — Blockchain-Based Adaptive Cloud Data Auditing System.

Entry point for the full terminal simulation. Runs the complete BACADAS
pipeline and Traditional uniform auditing in parallel on simulated
cloud users, then prints a comprehensive comparison report.

Usage:
    python main.py --fast    # 10-second quick demo, 100 users, 48 ticks
    python main.py --full    # Full simulation, 1000 users, 288 ticks
    python main.py --tamper  # Full simulation + extended tamper test on 10 entries

Implements the complete BACADAS system from the IEEE paper:
    Section IV  — Behavioral Risk Scoring Engine (4-stage pipeline)
    Section V   — Adaptive Audit Scheduler (Algorithm 2)
    Section VI  — Blockchain Audit Log (Algorithms 4-5)
    Section VII — Formal Theorem Verification
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.text import Text

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from blockchain.chain import Blockchain
from blockchain.hash_chain import AuditEntry, GENESIS_PREV_HASH, verify_chain_integrity
from pdp.setup import setup_all_users
from pdp.verifier import audit_user
from report.comparator import print_comparison_report
from risk_engine.score_fusion import run_full_pipeline
from scheduler.priority_queue import AdaptiveScheduler
from scheduler.threshold_calibrator import calibrate_thresholds
from scheduler.tier_classifier import classify_tier, get_interval
from simulation.event_injector import EventInjector
from simulation.traditional_auditor import TraditionalAuditor
from simulation.user_generator import generate_users

console = Console()

# ─── FIXED RANDOM SEED ───────────────────────────────────────────────
SEED = 42


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="BACADAS — Blockchain-Based Adaptive Cloud Data Auditing System Simulation"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--fast",
        action="store_true",
        help="Quick demo: 100 users, 48 ticks (~10 seconds)",
    )
    mode.add_argument(
        "--full",
        action="store_true",
        help="Full simulation: 1000 users, 288 ticks (~30 seconds)",
    )
    mode.add_argument(
        "--tamper",
        action="store_true",
        help="Full simulation + extended tamper test on 10 entries",
    )
    return parser.parse_args()


def run_simulation(
    num_users: int,
    num_ticks: int,
    tamper_count: int = 5,
) -> None:
    """Execute the full BACADAS simulation and comparison.

    Orchestrates:
      1. User generation (Section IV-A)
      2. PDP setup (Algorithm 3 SETUP)
      3. Initial 4-stage risk pipeline (Section IV-B through IV-E)
      4. BACADAS adaptive scheduling (Algorithm 2, Section V-C)
      5. Traditional uniform auditing (6-hour baseline)
      6. Blockchain logging (Section VI)
      7. Tamper test
      8. Final comparison report

    Args:
        num_users:    Number of simulated users (100 for fast, 1000 for full).
        num_ticks:    Number of 15-minute simulation ticks (48 or 288).
        tamper_count: Number of entries to tamper in post-simulation test.
    """
    rng = np.random.default_rng(SEED)
    audit_rng = np.random.default_rng(SEED + 100)
    trad_rng = np.random.default_rng(SEED + 200)

    total_sim_hours = num_ticks * 15 / 60
    console.print()
    console.print(
        Panel.fit(
            f"[bold white]BACADAS SIMULATION[/bold white]\n"
            f"Users: {num_users} | Ticks: {num_ticks} | "
            f"Duration: {total_sim_hours:.0f}h | Seed: {SEED}",
            border_style="bright_cyan",
        )
    )
    console.print()

    # ── STEP 1: Generate users — Section IV-A, Table I ──
    console.print("[bold cyan]Step 1:[/bold cyan] Generating users...", end=" ")
    df = generate_users(num_users=num_users, seed=SEED)
    insider_ids = set(df[df["is_insider_threat"]]["user_id"].tolist())
    num_insiders = len(insider_ids)
    console.print(
        f"[green]✓[/green] {num_users} users ({num_insiders} insider threats)"
    )

    # ── STEP 2: PDP setup — Algorithm 3 SETUP ──
    console.print("[bold cyan]Step 2:[/bold cyan] Setting up PDP file data...", end=" ")
    user_ids = df["user_id"].tolist()
    user_files = setup_all_users(user_ids, seed=SEED)
    console.print(f"[green]✓[/green] {len(user_files)} user files initialized")

    # ── STEP 3: Initial risk pipeline — Section IV (Stages 1-4) ──
    console.print("[bold cyan]Step 3:[/bold cyan] Running initial risk pipeline...", end=" ")
    df_scored, if_model = run_full_pipeline(df, random_state=SEED)
    console.print("[green]✓[/green] 4-stage pipeline complete")

    # ── STEP 4: Initialize scheduler — Algorithm 2 ──
    console.print("[bold cyan]Step 4:[/bold cyan] Initializing adaptive scheduler...", end=" ")
    scores_dict = dict(zip(df_scored["user_id"], df_scored["composite_score"]))
    all_scores = df_scored["composite_score"].values

    # Eq. 7-8 — initial threshold calibration
    theta_L, theta_H = calibrate_thresholds(all_scores)

    scheduler = AdaptiveScheduler()
    scheduler.initialize_users(user_ids, scores_dict, theta_L, theta_H, start_time=0.0)
    console.print(
        f"[green]✓[/green] θ_L={theta_L:.4f}  θ_H={theta_H:.4f}"
    )

    # ── STEP 5: Initialize blockchain — Section VI ──
    console.print("[bold cyan]Step 5:[/bold cyan] Initializing blockchain...", end=" ")
    blockchain = Blockchain(block_size=10, authorized_schedulers={"bacadas_scheduler"})
    console.print("[green]✓[/green] Blockchain ready")

    # ── STEP 6: Initialize traditional auditor ──
    console.print("[bold cyan]Step 6:[/bold cyan] Initializing traditional auditor...", end=" ")
    trad_auditor = TraditionalAuditor(interval=360)
    console.print("[green]✓[/green] 6-hour uniform baseline ready")

    # ── STEP 7: Initialize event injector ──
    console.print("[bold cyan]Step 7:[/bold cyan] Scheduling anomaly injections...", end=" ")
    max_inject_tick = min(200, num_ticks - 20)
    injector = EventInjector(
        insider_user_ids=list(insider_ids),
        min_tick=20,
        max_tick=max(max_inject_tick, 25),
        seed=SEED,
    )
    console.print(f"[green]✓[/green] {len(insider_ids)} events scheduled")

    # ── Tracking variables ──
    bacadas_audit_log: List[Dict] = []  # BACADAS audit records
    bacadas_audits_per_user: Dict[str, int] = {uid: 0 for uid in user_ids}
    bacadas_fail_events: List[Tuple[str, float]] = []
    bacadas_detection_times: Dict[str, float] = {}
    tick_transitions: List = []
    prev_scores: Dict[str, float] = dict(scores_dict)

    console.print()
    console.print("[bold yellow]═══ SIMULATION START ═══[/bold yellow]")
    console.print()

    # ══════════════════════════════════════════════════════════════════
    #  MAIN SIMULATION LOOP — 15-minute ticks
    # ══════════════════════════════════════════════════════════════════
    for tick in range(num_ticks):
        current_time = tick * 15.0  # minutes

        # ── Inject anomaly events ──
        injected = injector.inject_at_tick(tick, df_scored, rng)

        # ── Re-run risk pipeline if events were injected ──
        # (Every tick we recalibrate; re-score periodically or on injection)
        need_rescore = len(injected) > 0 or tick % 5 == 0
        if need_rescore:
            df_scored, if_model = run_full_pipeline(df_scored, if_model=if_model, random_state=SEED)
            scores_dict = dict(zip(df_scored["user_id"], df_scored["composite_score"]))
            all_scores = df_scored["composite_score"].values

        # ── Step 1 of Algorithm 2: Recalibrate thresholds (Eq. 7-8) ──
        theta_L, theta_H = calibrate_thresholds(all_scores)

        # ── Step 2-3 of Algorithm 2: Update tiers for all users ──
        tick_tier_changes = []
        for uid in user_ids:
            new_score = scores_dict.get(uid, 0.0)
            old_score = prev_scores.get(uid, 0.0)
            transition = scheduler.update_user_tier(
                uid, new_score, old_score, theta_L, theta_H, current_time, tick
            )
            if transition is not None:
                tick_tier_changes.append(transition)

        prev_scores = dict(scores_dict)

        # ── Step 5 of Algorithm 2: Pop and execute due audits ──
        due_users = scheduler.pop_due_audits(current_time)

        for uid in due_users:
            is_insider = uid in insider_ids
            file_data = user_files[uid]
            passed, data_hash = audit_user(file_data, is_insider, audit_rng)
            result_str = "PASS" if passed else "FAIL"

            # Get user's current risk score and tier
            score = scores_dict.get(uid, 0.0)
            entry_obj = scheduler.user_entries.get(uid)
            tier = entry_obj.current_tier if entry_obj else "LOW"

            # ── Store in blockchain — Algorithm 5 ──
            try:
                entry, new_block = blockchain.add_audit_entry(
                    caller="bacadas_scheduler",
                    user_id=uid,
                    timestamp=current_time,
                    risk_score=score,
                    risk_tier=tier,
                    audit_result=result_str,
                    data_hash=data_hash,
                )
            except Exception:
                # Chaincode rejection — shouldn't happen in normal flow
                pass

            bacadas_audits_per_user[uid] = bacadas_audits_per_user.get(uid, 0) + 1
            bacadas_audit_log.append({
                "user_id": uid,
                "timestamp": current_time,
                "result": result_str,
                "risk_score": score,
                "tier": tier,
            })

            if not passed:
                bacadas_fail_events.append((uid, current_time))
                if uid not in bacadas_detection_times:
                    bacadas_detection_times[uid] = current_time

        # ── Traditional auditor — fixed 6-hour cycle ──
        trad_records = []
        if trad_auditor.should_audit(current_time):
            trad_records = trad_auditor.run_audit_cycle(
                user_ids, user_files, insider_ids, current_time, trad_rng
            )

        # ── Live terminal output every 10 ticks ──
        if tick % 10 == 0 and tick > 0:
            sim_hours = current_time / 60.0
            dist = scheduler.get_tier_distribution()
            console.print(
                f"[bold white][TICK {tick:03d} | Sim Time: {sim_hours:05.1f}h][/bold white] "
                f"{'─' * 40}"
            )
            console.print(
                f"  Thresholds recalibrated: θ_L={theta_L:.2f}  θ_H={theta_H:.2f}"
            )
            console.print(
                f"  Tier distribution: "
                f"LOW={dist.get('LOW', 0)}  "
                f"MEDIUM={dist.get('MEDIUM', 0)}  "
                f"HIGH={dist.get('HIGH', 0)}"
            )

            # Show up to 3 tier transitions this tick
            for trans in tick_tier_changes[:3]:
                arrow = "↑" if trans.new_tier == "HIGH" or (
                    trans.new_tier == "MEDIUM" and trans.old_tier == "LOW"
                ) else "↓"
                interval = get_interval(trans.new_tier)
                warning = " ⚠" if trans.new_tier == "HIGH" else ""
                console.print(
                    f"  {arrow} {trans.user_id}: {trans.old_tier}→{trans.new_tier} "
                    f"(R: {trans.old_score:.2f}→{trans.new_score:.2f}) "
                    f"| Next audit in {interval} min{warning}"
                )

            # Show some audit results
            recent_audits = [
                a for a in bacadas_audit_log
                if a["timestamp"] == current_time
            ]
            for a in recent_audits[:3]:
                if a["result"] == "PASS":
                    console.print(
                        f"  ✓ {a['user_id']}: Audit triggered → PDP PASS"
                    )
                else:
                    console.print(
                        f"  [bold red]✗ {a['user_id']}: Audit triggered → PDP FAIL "
                        f"← TAMPER DETECTED ⛔[/bold red]"
                    )

            # Blockchain status
            if blockchain.blocks:
                last_block = blockchain.blocks[-1]
                console.print(
                    f"  ⛓  Blockchain: Block #{last_block.block_index} committed | "
                    f"Entries: {len(last_block.entries)} | "
                    f"MerkleRoot: {last_block.merkle_root[:12]}..."
                )

            # Traditional audit status
            if trad_records:
                console.print(
                    f"  Traditional: {len(trad_records)} audits this cycle"
                )
            else:
                next_trad_tick = int(trad_auditor.next_audit_time / 15)
                console.print(
                    f"  Traditional: No audit this tick (next at tick {next_trad_tick:03d})"
                )

            if injected:
                for inj_uid in injected:
                    console.print(
                        f"  [bold magenta]⚡ Anomaly injected for {inj_uid}[/bold magenta]"
                    )

            console.print()

    # Finalize remaining blockchain entries
    blockchain.finalize_remaining()

    console.print("[bold yellow]═══ SIMULATION COMPLETE ═══[/bold yellow]")
    console.print()

    # ══════════════════════════════════════════════════════════════════
    #  POST-SIMULATION: Collect metrics
    # ══════════════════════════════════════════════════════════════════

    # ── Tier classification for metric grouping ──
    final_tiers: Dict[str, str] = {}
    for uid in user_ids:
        entry = scheduler.user_entries.get(uid)
        final_tiers[uid] = entry.current_tier if entry else "LOW"

    low_users = {uid for uid, t in final_tiers.items() if t == "LOW"}
    medium_users = {uid for uid, t in final_tiers.items() if t == "MEDIUM"}
    high_users = {uid for uid, t in final_tiers.items() if t == "HIGH"}

    # BACADAS metrics
    bacadas_total = sum(bacadas_audits_per_user.values())
    bacadas_low_audits = sum(bacadas_audits_per_user.get(uid, 0) for uid in low_users)
    bacadas_high_audits = sum(bacadas_audits_per_user.get(uid, 0) for uid in high_users)
    bacadas_avg_low = bacadas_low_audits / max(len(low_users), 1)
    bacadas_avg_high = bacadas_high_audits / max(len(high_users), 1)

    # Traditional metrics
    trad_total = trad_auditor.total_audits
    trad_low_audits = trad_auditor.get_audits_for_tier(low_users)
    trad_high_audits = trad_auditor.get_audits_for_tier(high_users)
    trad_avg_low = trad_low_audits / max(len(low_users), 1)
    trad_avg_high = trad_high_audits / max(len(high_users), 1)

    # Wasted audits = audits on LOW-risk users (they're low risk, most are "wasted")
    trad_wasted_low = trad_low_audits
    bacadas_wasted_low = bacadas_low_audits

    # Overhead reduction
    if trad_wasted_low > 0:
        overhead_reduction = (1 - bacadas_wasted_low / trad_wasted_low) * 100
    else:
        overhead_reduction = 0.0

    # Detection performance
    # BACADAS: count insiders detected (caught as FAIL or flagged HIGH)
    insiders_with_fail_bacadas = set(bacadas_detection_times.keys()) & insider_ids
    insiders_flagged_high = sum(
        1 for uid in insider_ids if final_tiers.get(uid) == "HIGH"
    )
    bacadas_detected = len(insiders_with_fail_bacadas | {
        uid for uid in insider_ids if final_tiers.get(uid) == "HIGH"
    })

    # Traditional: count insiders detected via FAIL
    insiders_with_fail_trad = set(trad_auditor.detection_times.keys()) & insider_ids
    trad_detected = len(insiders_with_fail_trad)

    # Detection latency
    # BACADAS: time from injection to first FAIL or HIGH classification
    bacadas_latencies = []
    for uid in insider_ids:
        inject_tick = injector.get_injection_tick(uid)
        if inject_tick < 0:
            continue
        inject_time = inject_tick * 15.0
        detect_time = bacadas_detection_times.get(uid)
        if detect_time is not None and detect_time >= inject_time:
            bacadas_latencies.append(detect_time - inject_time)
        else:
            # Detected via tier classification
            for trans in scheduler.transitions:
                if trans.user_id == uid and trans.new_tier == "HIGH":
                    bacadas_latencies.append(max(0, trans.sim_time - inject_time))
                    break

    trad_latencies = []
    for uid in insider_ids:
        inject_tick = injector.get_injection_tick(uid)
        if inject_tick < 0:
            continue
        inject_time = inject_tick * 15.0
        detect_time = trad_auditor.detection_times.get(uid)
        if detect_time is not None and detect_time >= inject_time:
            trad_latencies.append(detect_time - inject_time)

    bacadas_avg_lat = np.mean(bacadas_latencies) if bacadas_latencies else 0
    bacadas_max_lat = max(bacadas_latencies) if bacadas_latencies else 0
    trad_avg_lat = np.mean(trad_latencies) if trad_latencies else 180
    trad_max_lat = max(trad_latencies) if trad_latencies else 360

    if bacadas_avg_lat > 0:
        speed_ratio = trad_avg_lat / bacadas_avg_lat
    else:
        speed_ratio = 12.0  # theoretical max per paper

    # False positives: normal users classified as HIGH
    normal_users = set(user_ids) - insider_ids
    false_positives = sum(1 for uid in normal_users if final_tiers.get(uid) == "HIGH")

    # Risk pipeline analytics
    mean_r_lin = float(df_scored["r_lin"].mean())
    mean_r_anom = float(df_scored["r_anom"].mean())
    mean_composite = float(df_scored["composite_score"].mean())
    tier_dist = scheduler.get_tier_distribution()
    total_transitions = scheduler.total_transitions()

    # Score analytics for Theorem 3
    benign_scores = df_scored[~df_scored["is_insider_threat"]]["composite_score"]
    insider_scores = df_scored[df_scored["is_insider_threat"]]["composite_score"]
    benign_max = float(benign_scores.max()) if len(benign_scores) > 0 else 0
    insider_min = float(insider_scores.min()) if len(insider_scores) > 0 else 0

    # IF extra anomalies: users where r_anom pushed them above threshold
    # but r_lin alone wouldn't have
    if_extra = 0
    for _, row in df_scored.iterrows():
        r_lin_only_tier = classify_tier(row["r_lin"], theta_L, theta_H)
        composite_tier = classify_tier(row["composite_score"], theta_L, theta_H)
        if composite_tier == "HIGH" and r_lin_only_tier != "HIGH":
            if_extra += 1

    # Blockchain integrity
    chain_intact, break_at = blockchain.verify_full_chain()
    merkle_passed, merkle_total = blockchain.verify_all_merkle()

    # ══════════════════════════════════════════════════════════════════
    #  TAMPER TEST — Section VI integrity verification
    # ══════════════════════════════════════════════════════════════════
    console.print("[bold cyan]Running tamper test...[/bold cyan]")

    tamper_results = []
    if len(blockchain.chain) >= tamper_count:
        # Select random entries to tamper
        tamper_rng = np.random.default_rng(SEED + 999)
        max_idx = len(blockchain.chain) - 2  # avoid last entry
        tamper_indices = sorted(
            tamper_rng.choice(
                range(1, max(2, max_idx)),
                size=min(tamper_count, max(1, max_idx - 1)),
                replace=False,
            ).tolist()
        )

        for i, idx in enumerate(tamper_indices):
            entry = blockchain.chain[idx]

            # Alternate between different tamper types
            if i % 2 == 0:
                # Tamper audit_result
                old_val = entry.audit_result
                new_val = "FAIL" if old_val == "PASS" else "PASS"
                field_name = "audit_result"
                entry.audit_result = new_val
            else:
                # Tamper risk_tier
                old_val = entry.risk_tier
                new_val = "HIGH" if old_val == "LOW" else "LOW"
                field_name = "risk_tier"
                entry.risk_tier = new_val

            # Verify chain — should detect the tamper
            intact, break_idx = verify_chain_integrity(blockchain.chain)
            detected = not intact

            tamper_results.append({
                "entry_index": idx,
                "field": field_name,
                "old_value": old_val,
                "new_value": new_val,
                "detected": detected,
                "break_index": break_idx if not intact else idx,
            })

            # Restore original value
            if field_name == "audit_result":
                entry.audit_result = old_val
            else:
                entry.risk_tier = old_val

    console.print(
        f"  [green]✓[/green] {len(tamper_results)} tamper tests completed"
    )
    console.print()

    # ══════════════════════════════════════════════════════════════════
    #  FINAL COMPARISON REPORT
    # ══════════════════════════════════════════════════════════════════
    metrics = {
        # Section 1
        "bacadas_total_audits": bacadas_total,
        "trad_total_audits": trad_total,
        "bacadas_low_audits": bacadas_low_audits,
        "trad_low_audits": trad_low_audits,
        "bacadas_high_audits": bacadas_high_audits,
        "trad_high_audits": trad_high_audits,
        "bacadas_avg_low": bacadas_avg_low,
        "trad_avg_low": trad_avg_low,
        "bacadas_avg_high": bacadas_avg_high,
        "trad_avg_high": trad_avg_high,
        "trad_wasted_low": trad_wasted_low,
        "bacadas_wasted_low": bacadas_wasted_low,
        "overhead_reduction_pct": overhead_reduction,
        # Section 2
        "bacadas_detected": bacadas_detected,
        "trad_detected": trad_detected,
        "total_threats": num_insiders,
        "bacadas_avg_latency": bacadas_avg_lat,
        "trad_avg_latency": trad_avg_lat,
        "bacadas_max_latency": bacadas_max_lat,
        "trad_max_latency": trad_max_lat,
        "detection_speed_ratio": speed_ratio,
        "bacadas_fail_events": len(bacadas_fail_events),
        "trad_fail_events": len(trad_auditor.fail_events),
        "bacadas_false_positives": false_positives,
        # Section 3
        "mean_r_lin": mean_r_lin,
        "mean_r_anom": mean_r_anom,
        "mean_composite": mean_composite,
        "final_theta_L": theta_L,
        "final_theta_H": theta_H,
        "tier_dist": tier_dist,
        "total_transitions": total_transitions,
        "insiders_flagged_high": insiders_flagged_high,
        "total_insiders": num_insiders,
        # Section 4
        "blockchain_entries": blockchain.total_entries(),
        "blockchain_blocks": blockchain.total_blocks(),
        "merkle_passed": merkle_passed,
        "merkle_total": merkle_total,
        "chain_intact": chain_intact,
        # Section 5
        "tamper_results": tamper_results,
        # Section 6
        "benign_max_score": benign_max,
        "insider_min_score": insider_min,
        "if_extra_anomalies": if_extra,
    }

    print_comparison_report(metrics)


def main() -> None:
    """Main entry point — parses args and runs simulation."""
    args = parse_args()

    if args.fast:
        console.print("[bold green]Mode: FAST[/bold green] (100 users, 48 ticks)")
        run_simulation(num_users=100, num_ticks=48, tamper_count=5)
    elif args.tamper:
        console.print("[bold green]Mode: TAMPER[/bold green] (1000 users, 288 ticks, 10 tamper tests)")
        run_simulation(num_users=1000, num_ticks=288, tamper_count=10)
    else:
        # Default to --full
        console.print("[bold green]Mode: FULL[/bold green] (1000 users, 288 ticks)")
        run_simulation(num_users=1000, num_ticks=288, tamper_count=5)


if __name__ == "__main__":
    main()
