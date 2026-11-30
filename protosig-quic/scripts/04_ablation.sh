#!/bin/bash
# Table 2: one part of the design removed at a time (seed 1), and the model with packets 1-8 zeroed.
source "$(dirname "$0")/common.sh"
train fab_no_softbalance $FINAL --seed 1 --balance-power -1 --cap 10000
train fab_no_views       $FINAL --seed 1 --view-dropout 0
train fab_no_aux         $FINAL --seed 1 --aux none
train fab_no_aug         $FINAL --seed 1 --aug off
train fab_fixedK         $FINAL --seed 1 --k-mode fixed --k 8
train fab_none           $FINAL --seed 1 --balance-power -1 --cap 10000 --view-dropout 0 --aux none --aug off --k-mode fixed --k 8
train r7_nohs            $FINAL --seed 1 --zero-first 8
