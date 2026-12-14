#!/bin/bash
# Submit and supervise the main batch from a login node.
#
# - submits the five chunks one at a time, so at most one job is ever pending
#   (MAX_PEND_JOBS=1) and the user's job-slot budget (MAX=5 on this cluster,
#   confirmed with busers) is never exceeded;
# - checks the three pilot anchors before every submission and pauses with a
#   written diagnosis if an anchor run is missing/invalid or if an anchor at
#   sigma^2=1e-3 has KS >= ANCHOR_KS_MAX;
# - if a 4-GPU job stays pending for FALLBACK_WAIT_SECONDS for resource reasons,
#   cancels it while still pending and resubmits the chunk with 2 GPUs;
# - if a job ends with an incomplete manifest, resubmits that chunk once
#   (completed runs are skipped by the worker);
# - after every chunk is done, concatenates the per-job manifests into
#   <submit-dir>/manifest.tsv and writes <submit-dir>/summary.md.
#
# The submission directory defaults to logs/jobs/main_batch_submit_<timestamp>.
# Set SUBMIT_DIR to resume an interrupted submitter from its state.tsv.
#
# Environment:
#   DRY_RUN=1                print the exact bsub commands; submit nothing
#   SUBMIT_DIR=...           resume/continue with an existing state file
#   FALLBACK_WAIT_SECONDS    pending wait before the 2-GPU fallback (default 1200)
#   POLL_SECONDS             polling interval (default 60)
#   ANCHOR_KS_MAX            anomaly threshold for the 1e-3 anchors (default 0.5)
#   MAX_SLOTS                user job-slot budget (default: busers MAX, else 5)
#   JOB_SLOTS                LSF -n slots per job (default 1: four GPU workers
#                            share one slot, so five 4-GPU jobs fit in 5 slots)
#   FORCE_RERUN=1            passed through to the workers
#
# Run from the repository root after user confirmation:
#   nohup bash scripts/submit_main_batch.sh >/dev/null 2>&1 &
#   tail -f logs/jobs/main_batch_submit_*/submit.log
set -uo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_root" || exit 2

run_list=${RUN_LIST:-${repo_root}/scripts/runs/main_batch.tsv}
num_chunks=${NUM_CHUNKS:-5}
poll_seconds=${POLL_SECONDS:-60}
fallback_wait=${FALLBACK_WAIT_SECONDS:-1200}
anchor_ks_max=${ANCHOR_KS_MAX:-0.5}
job_slots=${JOB_SLOTS:-1}
max_slots=${MAX_SLOTS:-}
dry_run=${DRY_RUN:-0}
force_rerun=${FORCE_RERUN:-0}

if [[ -z "$max_slots" ]]; then
    # The cluster quota is a job-slot limit (busers MAX), not a job-count
    # limit: one 4-GPU job with -n 4 consumes four of the five slots.
    max_slots=$(busers -o "max" "$USER" 2>/dev/null | awk 'NR == 2 { print $1 }' \
        | tr -d '[:space:]')
    if [[ ! "$max_slots" =~ ^[0-9]+$ ]]; then
        max_slots=5
    fi
fi
if [[ ! "$job_slots" =~ ^[0-9]+$ ]] || (( job_slots < 1 )); then
    printf 'JOB_SLOTS must be a positive integer, got %q\n' "$job_slots" >&2
    exit 2
fi

if [[ -n "${SUBMIT_DIR:-}" ]]; then
    submit_dir=$SUBMIT_DIR
else
    submit_dir="${repo_root}/logs/jobs/main_batch_submit_$(date '+%Y%m%d_%H%M%S')"
fi
state_file="${submit_dir}/state.tsv"
manifest_file="${submit_dir}/manifest.tsv"
summary_file="${submit_dir}/summary.md"
anchor_diagnosis="${submit_dir}/anchor_diagnosis.md"

log() {
    printf '[%s] %s\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$*"
}

die() {
    log "ERROR: $*"
    exit 1
}

if [[ ! -f "$run_list" ]]; then
    printf 'run list not found: %s\n' "$run_list" >&2
    exit 2
fi

# ---------------------------------------------------------------------------
# Static run list / chunk plan
# ---------------------------------------------------------------------------
declare -A expected_rows=()
while IFS=$'\t' read -r chunk rows; do
    expected_rows[$chunk]=$rows
done < <(awk -F'\t' '
    /^[[:space:]]*#/ || NF == 0 { next }
    NF != 10 { printf "malformed run list row: %s\n", $0 > "/dev/stderr"; exit 3 }
    { count[$10]++ }
    END { for (c in count) printf "%s\t%s\n", c, count[c] }
' "$run_list" | sort -n)

total_runs=0
for ((chunk = 1; chunk <= num_chunks; chunk++)); do
    if [[ -z "${expected_rows[$chunk]:-}" ]]; then
        printf 'chunk %s is missing from %s\n' "$chunk" "$run_list" >&2
        exit 2
    fi
    total_runs=$((total_runs + expected_rows[$chunk]))
done
if [[ -n "${expected_rows[$((num_chunks + 1))]:-}" ]]; then
    printf 'run list has chunks beyond NUM_CHUNKS=%s\n' "$num_chunks" >&2
    exit 2
fi
if (( total_runs == 0 )); then
    printf 'run list %s is empty\n' "$run_list" >&2
    exit 2
fi

anchor_check() {
    local diagnosis=${1:-}
    local args=(
        --output-root "${repo_root}/outputs/sphere_correlated"
        --ks-max "$anchor_ks_max"
    )
    if [[ -n "$diagnosis" ]]; then
        args+=(--diagnosis "$diagnosis")
    fi
    uv run --no-sync python "${repo_root}/scripts/check_anchors.py" "${args[@]}"
}

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
declare -A chunk_job_name=() chunk_job_id=() chunk_gpus=()
declare -A chunk_status=() chunk_submissions=() chunk_retries=()

initialize_state() {
    local chunk
    for ((chunk = 1; chunk <= num_chunks; chunk++)); do
        chunk_status[$chunk]=not_submitted
        chunk_submissions[$chunk]=0
        chunk_retries[$chunk]=0
    done
}

load_state() {
    initialize_state
    [[ -f "$state_file" ]] || return 0
    local chunk name id gpus status submissions retries
    while IFS=$'\t' read -r chunk name id gpus status submissions retries; do
        [[ -z "$chunk" || "$chunk" == "chunk" ]] && continue
        if [[ -z "${expected_rows[$chunk]:-}" ]]; then
            log "state file has unknown chunk $chunk; ignoring that row"
            continue
        fi
        [[ "$name" == "-" ]] && name=""
        [[ "$id" == "-" ]] && id=""
        if [[ -n "$id" && ! "$id" =~ ^[0-9]+$ ]]; then
            log "ignoring malformed job id '$id' for chunk $chunk"
            id=""
        fi
        chunk_job_name[$chunk]=$name
        chunk_job_id[$chunk]=$id
        chunk_gpus[$chunk]=$gpus
        chunk_status[$chunk]=$status
        chunk_submissions[$chunk]=$submissions
        chunk_retries[$chunk]=$retries
    done <"$state_file"
    log "resumed state from $state_file"
}

save_state() {
    local tmp="${state_file}.tmp"
    {
        printf 'chunk\tjob_name\tjob_id\tgpus\tstatus\tsubmissions\tretries\n'
        local chunk
        for ((chunk = 1; chunk <= num_chunks; chunk++)); do
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                "$chunk" "${chunk_job_name[$chunk]:--}" \
                "${chunk_job_id[$chunk]:--}" "${chunk_gpus[$chunk]:-0}" \
                "${chunk_status[$chunk]:-not_submitted}" \
                "${chunk_submissions[$chunk]:-0}" "${chunk_retries[$chunk]:-0}"
        done
    } >"$tmp"
    mv "$tmp" "$state_file"
}

# ---------------------------------------------------------------------------
# LSF helpers
# ---------------------------------------------------------------------------
job_state() {
    local id=$1
    [[ -n "$id" ]] || {
        printf 'UNKNOWN\n'
        return 1
    }
    local stat
    stat=$(bjobs -noheader -o "stat" "$id" 2>/dev/null | head -n1 | tr -d '[:space:]')
    if [[ -n "$stat" ]]; then
        printf '%s\n' "$stat"
        return 0
    fi
    local line
    line=$(bhist -l "$id" 2>/dev/null | grep -m1 -o 'Status <[A-Za-z]*>' || true)
    if [[ -n "$line" ]]; then
        line=${line#Status <}
        printf '%s\n' "${line%>}"
        return 0
    fi
    printf 'UNKNOWN\n'
    return 1
}

pending_reason() {
    bjobs -l "$1" 2>/dev/null | sed -n '/PENDING REASONS/,/^[[:space:]]*$/p' || true
}

is_resource_reason() {
    # A per-user job-slot limit is a quota problem, not a 4-GPU placement
    # problem; falling back to 2 GPUs would not help.
    if grep -Eqi 'job slot limit|pending job threshold|queue is not available' \
        <<<"$1"; then
        return 1
    fi
    grep -Eqi 'host resources|gpus?|memory|resources' <<<"$1"
}

slots_for_gpus() {
    local gpus=$1 slots=$job_slots
    if (( slots > gpus )); then
        slots=$gpus
    fi
    printf '%s' "$slots"
}

user_slot_counts() {
    local stats used pend
    stats=$(bjobs -u "$USER" -noheader -o "stat nreq_slot" 2>/dev/null || true)
    used=$(awk 'NF { n += ($2 ~ /^[0-9]+$/ ? $2 : 1) } END { print n + 0 }' \
        <<<"$stats")
    pend=$(awk '$1 == "PEND" { n++ } END { print n + 0 }' <<<"$stats")
    printf '%s %s\n' "$used" "$pend"
}

wait_for_capacity() {
    local slots_needed=$1
    while :; do
        local used pend
        read -r used pend < <(user_slot_counts)
        if (( used + slots_needed <= max_slots && pend == 0 )); then
            return 0
        fi
        log "waiting for capacity: used_slots=$used needed=$slots_needed budget=$max_slots pending_jobs=$pend"
        sleep "$poll_seconds"
    done
}

job_log_dir() {
    local chunk=$1
    printf '%s/logs/jobs/%s_%s\n' "$repo_root" \
        "${chunk_job_name[$chunk]}" "${chunk_job_id[$chunk]}"
}

job_manifest() {
    printf '%s/manifest.tsv\n' "$(job_log_dir "$1")"
}

manifest_complete() {
    local chunk=$1
    local path
    path=$(job_manifest "$chunk")
    [[ -f "$path" ]] || return 1
    local rows
    rows=$(( $(wc -l <"$path") - 1 ))
    if (( rows != expected_rows[$chunk] )); then
        return 1
    fi
    local missing
    missing=$(awk -F'\t' -v chunk="$chunk" '
        NR == FNR {
            if ($0 !~ /^[[:space:]]*#/ && NF == 10 && $10 == chunk) {
                expected[$1] = 1
            }
            next
        }
        FNR == 1 { next }
        { seen[$1]++ }
        END {
            for (id in expected) {
                if (seen[id] != 1) {
                    print id
                }
            }
        }
    ' "$run_list" "$path")
    [[ -z "$missing" ]]
}

# ---------------------------------------------------------------------------
# Submission
# ---------------------------------------------------------------------------
submit_chunk() {
    local chunk=$1 gpus=$2
    local name="main_batch_${chunk}"
    local slots
    slots=$(slots_for_gpus "$gpus")

    if [[ "$dry_run" != "1" ]]; then
        if ! anchor_check "$anchor_diagnosis"; then
            log "anchor anomaly; pausing submission before chunk $chunk"
            log "diagnosis: $anchor_diagnosis"
            return 1
        fi
    fi

    local env_spec="all,~DRY_RUN,~FORCE_RERUN,MAIN_BATCH_CHUNK=${chunk},MAIN_BATCH_GPUS=${gpus}"
    if [[ "$force_rerun" == "1" ]]; then
        env_spec="all,~DRY_RUN,FORCE_RERUN=1,MAIN_BATCH_CHUNK=${chunk},MAIN_BATCH_GPUS=${gpus}"
    fi
    local cmd=(
        bsub -J "$name" -n "$slots"
        -gpu "num=${gpus}:mode=exclusive_process"
        -oo "${repo_root}/logs/lsf/${name}_%J.out"
        -eo "${repo_root}/logs/lsf/${name}_%J.err"
        -env "$env_spec"
    )

    if [[ "$dry_run" == "1" ]]; then
        log "DRY_RUN would submit chunk $chunk with $gpus GPUs:"
        printf '  %s ' "${cmd[@]}"
        printf '< %s\n' "${repo_root}/scripts/run_main_batch.sh"
        return 0
    fi

    local output rc=0
    local attempt
    for attempt in 1 2 3; do
        output=$("${cmd[@]}" <"${repo_root}/scripts/run_main_batch.sh" 2>&1)
        rc=$?
        printf '%s\n' "$output"
        (( rc == 0 )) && break
        log "bsub failed for chunk $chunk (attempt $attempt, rc=$rc)"
        sleep "$poll_seconds"
    done
    if (( rc != 0 )); then
        log "giving up on bsub for chunk $chunk"
        return 1
    fi

    local id
    id=$(sed -n 's/^Job <\([0-9][0-9]*\)>.*/\1/p' <<<"$output" | head -n1)
    if [[ -z "$id" ]]; then
        log "could not parse job id from bsub output for chunk $chunk"
        return 1
    fi

    chunk_job_name[$chunk]=$name
    chunk_job_id[$chunk]=$id
    chunk_gpus[$chunk]=$gpus
    chunk_status[$chunk]=submitted
    chunk_submissions[$chunk]=$(( ${chunk_submissions[$chunk]:-0} + 1 ))
    save_state
    log "chunk $chunk submitted as $name job $id with $gpus GPUs and $slots slot(s)"
    return 0
}

wait_until_launched() {
    local chunk=$1
    local id=${chunk_job_id[$chunk]}
    local gpus=${chunk_gpus[$chunk]}
    local pending_since
    pending_since=$(date +%s)
    local unknown_since=0
    local fell_back=0
    local stat

    while :; do
        stat=$(job_state "$id" 2>/dev/null || true)
        case "$stat" in
            RUN|DONE|EXIT)
                return 0
                ;;
            PEND)
                local now
                now=$(date +%s)
                if (( gpus == 4 && fell_back == 0 && \
                      now - pending_since >= fallback_wait )); then
                    local reason
                    reason=$(pending_reason "$id")
                    if is_resource_reason "$reason"; then
                        log "chunk $chunk: 4-GPU job $id pending for $((now - pending_since))s without placement; resubmitting with 2 GPUs"
                        log "pending reasons: $(tr '\n' ' ' <<<"$reason")"
                        if ! bkill "$id" >/dev/null 2>&1; then
                            log "warning: bkill $id failed; checking whether the job started anyway"
                        fi
                        local waited=0 after
                        while :; do
                            after=$(job_state "$id" 2>/dev/null || true)
                            case "$after" in
                                RUN)
                                    log "chunk $chunk: job $id started despite bkill; keeping the 4-GPU job"
                                    return 0
                                    ;;
                                DONE|EXIT|UNKNOWN)
                                    break
                                    ;;
                            esac
                            sleep 5
                            waited=$((waited + 5))
                            if (( waited >= 300 )); then
                                log "chunk $chunk: job $id is still $after 300s after bkill; refusing to submit a duplicate"
                                return 1
                            fi
                        done
                        wait_for_capacity "$(slots_for_gpus 2)"
                        submit_chunk "$chunk" 2 || return 1
                        id=${chunk_job_id[$chunk]}
                        gpus=2
                        fell_back=1
                        pending_since=$(date +%s)
                        continue
                    fi
                    log "chunk $chunk: job $id pending for $((now - pending_since))s; reason is not a placement issue, still waiting"
                    pending_since=$now
                fi
                unknown_since=0
                sleep "$poll_seconds"
                ;;
            UNKNOWN)
                local now
                now=$(date +%s)
                if (( unknown_since == 0 )); then
                    unknown_since=$now
                elif (( now - unknown_since >= 600 )); then
                    log "chunk $chunk: job $id is unknown to LSF for $((now - unknown_since))s"
                    return 1
                fi
                sleep "$poll_seconds"
                ;;
            *)
                unknown_since=0
                sleep "$poll_seconds"
                ;;
        esac
    done
}

wait_until_finished() {
    local chunk=$1
    local id=${chunk_job_id[$chunk]}
    local stat unknown_since=0 now
    while :; do
        stat=$(job_state "$id" 2>/dev/null || true)
        case "$stat" in
            DONE|EXIT)
                return 0
                ;;
            UNKNOWN)
                now=$(date +%s)
                if (( unknown_since == 0 )); then
                    unknown_since=$now
                elif (( now - unknown_since >= 600 )); then
                    log "chunk $chunk: job $id is unknown to LSF for $((now - unknown_since))s"
                    return 1
                fi
                sleep "$poll_seconds"
                ;;
            *)
                unknown_since=0
                sleep "$poll_seconds"
                ;;
        esac
    done
}

write_chunk_diagnosis() {
    local chunk=$1
    local path="${submit_dir}/failure_diagnosis_chunk_${chunk}.md"
    {
        printf '# Main batch chunk %s failure diagnosis\n\n' "$chunk"
        printf -- '- time: %s\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')"
        printf -- '- job name: %s\n' "${chunk_job_name[$chunk]:-}"
        printf -- '- job id: %s\n' "${chunk_job_id[$chunk]:-}"
        printf -- '- GPUs: %s\n' "${chunk_gpus[$chunk]:-}"
        printf -- '- job state: %s\n' "$(job_state "${chunk_job_id[$chunk]}" 2>/dev/null || true)"
        printf -- '- expected runs: %s\n' "${expected_rows[$chunk]}"
        printf -- '- manifest: `%s`\n' "$(job_manifest "$chunk")"
        printf -- '- log dir: `%s`\n' "$(job_log_dir "$chunk")"
        if [[ -f "$(job_manifest "$chunk")" ]]; then
            printf '\n## Manifest status counts\n\n'
            awk -F'\t' 'NR > 1 { count[$6]++ } END { for (s in count) printf "- %s: %s\n", s, count[s] }' \
                "$(job_manifest "$chunk")"
        fi
        printf '\nSubmission paused; inspect the logs before resuming with SUBMIT_DIR=%s.\n' \
            "$submit_dir"
    } >"$path"
    log "wrote failure diagnosis: $path"
}

# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------
if [[ "$dry_run" == "1" ]]; then
    printf 'DRY_RUN main batch plan\n'
    printf 'run list: %s (%s runs in %s chunks)\n' \
        "$run_list" "$total_runs" "$num_chunks"
    if ! anchor_check ""; then
        printf 'anchor check failed; real submission would pause here\n'
        exit 1
    fi
    for ((chunk = 1; chunk <= num_chunks; chunk++)); do
        printf 'chunk %s: %s runs\n' "$chunk" "${expected_rows[$chunk]}"
        submit_chunk "$chunk" 4 || exit 1
    done
    printf 'slots: %s per job; budget: %s (busers MAX)\n' "$job_slots" "$max_slots"
    printf 'fallback: a 4-GPU job pending for %ss for host-resource reasons is cancelled while pending and resubmitted with 2 GPUs\n' \
        "$fallback_wait"
    printf 'aggregate: %s + scripts/summarize_main_batch.py -> %s\n' \
        "$manifest_file" "$summary_file"
    exit 0
fi

# ---------------------------------------------------------------------------
# Real run
# ---------------------------------------------------------------------------
mkdir -p "$submit_dir" "${repo_root}/logs/lsf"
exec > >(tee -a "${submit_dir}/submit.log") 2>&1

log "main batch submitter starting"
log "run list: $run_list ($total_runs runs in $num_chunks chunks)"
log "submit dir: $submit_dir"
log "fallback wait: ${fallback_wait}s; poll: ${poll_seconds}s; anchor KS max: ${anchor_ks_max}; job slots: ${job_slots}; slot budget: ${max_slots}"

load_state

# Phase 1: make sure every chunk has been submitted at least once, never
# leaving more than one pending job behind.
for ((chunk = 1; chunk <= num_chunks; chunk++)); do
    status=${chunk_status[$chunk]:-not_submitted}
    case "$status" in
        done)
            log "chunk $chunk already done"
            continue
            ;;
        failed)
            die "chunk $chunk is marked failed in $state_file; inspect the diagnosis first"
            ;;
    esac

    if [[ -z "${chunk_job_id[$chunk]:-}" ]]; then
        wait_for_capacity "$(slots_for_gpus 4)"
        submit_chunk "$chunk" 4 || die "could not submit chunk $chunk"
        wait_until_launched "$chunk" || die "chunk $chunk did not launch"
    else
        log "chunk $chunk already has job ${chunk_job_id[$chunk]} (state=$(job_state "${chunk_job_id[$chunk]}" 2>/dev/null || true)); ensuring it launched"
        wait_until_launched "$chunk" || die "chunk $chunk did not launch"
    fi
done

# Phase 2: wait for every job to reach a final state, then reconcile manifests.
while :; do
    for ((chunk = 1; chunk <= num_chunks; chunk++)); do
        status=${chunk_status[$chunk]}
        case "$status" in
            done|failed) continue ;;
        esac
        log "waiting for chunk $chunk job ${chunk_job_id[$chunk]} to finish"
        wait_until_finished "$chunk" || die "lost chunk $chunk job"
    done

    reconcile_pending=0
    failed_any=0
    for ((chunk = 1; chunk <= num_chunks; chunk++)); do
        status=${chunk_status[$chunk]}
        case "$status" in
            done)
                continue
                ;;
            failed)
                failed_any=1
                continue
                ;;
        esac

        if manifest_complete "$chunk"; then
            chunk_status[$chunk]=done
            save_state
            log "chunk $chunk complete ($(job_manifest "$chunk"))"
            continue
        fi

        if (( ${chunk_retries[$chunk]:-0} < 1 )); then
            chunk_retries[$chunk]=1
            chunk_status[$chunk]=submitted
            save_state
            log "chunk $chunk ended with an incomplete manifest; resubmitting once with ${chunk_gpus[$chunk]:-4} GPUs"
            wait_for_capacity "$(slots_for_gpus "${chunk_gpus[$chunk]:-4}")"
            submit_chunk "$chunk" "${chunk_gpus[$chunk]:-4}" \
                || die "could not resubmit chunk $chunk"
            wait_until_launched "$chunk" || die "chunk $chunk did not launch on retry"
            reconcile_pending=1
        else
            chunk_status[$chunk]=failed
            save_state
            write_chunk_diagnosis "$chunk"
            failed_any=1
        fi
    done

    if (( failed_any )); then
        break
    fi
    if (( reconcile_pending == 0 )); then
        break
    fi
    sleep "$poll_seconds"
done

aggregate_status=0
for ((chunk = 1; chunk <= num_chunks; chunk++)); do
    if [[ "${chunk_status[$chunk]}" == "failed" ]]; then
        aggregate_status=1
    fi
done

{
    printf 'run_id\tmethod\tnoise_type\tsig2\tseed\tstatus\tattempts\twall_seconds\tstart\tend\thost\tcuda_visible_devices\tks\trun_dir\tchunk\tjob_tag\n'
    for ((chunk = 1; chunk <= num_chunks; chunk++)); do
        path=$(job_manifest "$chunk")
        if [[ -f "$path" ]]; then
            tail -n +2 "$path"
        fi
    done
} >"$manifest_file"
log "aggregate manifest: $manifest_file"

if ! uv run --no-sync python "${repo_root}/scripts/summarize_main_batch.py" \
    --run-list "$run_list" --manifest "$manifest_file" --output "$summary_file"; then
    aggregate_status=1
fi
log "summary: $summary_file"

if (( aggregate_status != 0 )); then
    log "main batch finished with failures; inspect state.tsv, manifests and diagnoses"
    exit 1
fi
log "main batch complete: all ${total_runs} runs attempted"
exit 0
