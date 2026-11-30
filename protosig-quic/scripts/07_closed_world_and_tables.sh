#!/bin/bash
# 102-service (closed-world) scores, inference time, and all tables of the paper (paper_results/).
source "$(dirname "$0")/common.sh"
cw() { local out=$1; shift; [ -f "$out/report.md" ] || $PY protosig.py --stage closed --runs "$@" --out "$out" > "$out.log" 2>&1; }
cw fin_s1_cw fin_s1; cw fin_s2_cw fin_s2; cw fin_s3_cw fin_s3
cw fin_ens_cw fin_s1 fin_s2 fin_s3
cw r7_nohs_cw r7_nohs
$PY protosig.py --stage latency --runs fin_s1 > fin_latency.log 2>&1     # run on an otherwise idle GPU
rm -rf paper_results
$PY protosig.py --stage paper --final fin_s1 fin_s2 fin_s3 --ensemble-dir fin_ens \
    --closed-final fin_s1_cw fin_s2_cw fin_s3_cw --closed-ensemble fin_ens_cw \
    --ablation no_soft_balance=fab_no_softbalance no_two_views=fab_no_views no_raw_fields_phist=fab_no_aux \
               no_shift_augmentation=fab_no_aug fixed_K8=fab_fixedK all_off=fab_none \
               no_size_tokens=r4_twobranch no_two_branch=r4_tokens no_tokens_no_two_branch=abl_no_provider \
               plus_provider_head=final_s1 \
               aug_250B=r3_shift250 aug_packets_3_16=r3_shift3to16 aug_3_16_250B=r3_shift3to16_250 soft_balance_q07=r3_q07 \
               width128_4M=r5_epoch4m width128_8M=r6_epoch8m width128_2M=r4_both \
               server_full_exact_2M=r5_srvexact tokens_512_d32_2M=r5_tok512d32 signature_adaptation=r6_adapt \
               no_handshake_zero8=r7_nohs no_handshake_zero8_closed102=r7_nohs_cw \
    --out paper_results > paper_stage.log 2>&1
$PY figures/make_figures.py --drift-report raw_stats/raw_report.md \
    --signatures paper_results/signatures.md --confusions paper_results/confusions.csv --out figures
say "tables in paper_results/, figures in figures/"
