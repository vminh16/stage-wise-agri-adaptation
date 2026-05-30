# Baseline Audit Context

Date: 2026-05-28
Workspace: C:\Users\USER\Desktop\SWAT

## Current Task

Analyze the first executed baseline comprehensively, verify whether reported
accuracy is trustworthy, and evaluate feasibility for the agricultural
folder-level recognition research direction.

## Audit Scope

- Read the current repository layout folder by folder.
- Identify baseline code, manifests, splits, metrics, logs, curves, checkpoints,
  and result artifacts.
- Verify that the baseline uses the intended 30 folder-level classes.
- Cross-check split sizes, class coverage, metric calculation, and reported
  accuracy.
- Separate evidence from assumptions before drawing research conclusions.

## Active Research Definition

The main task is 30-class folder-level agricultural recognition on
`data/tlu-states/images`. Product labels are secondary metadata for grouped
analysis, not the primary training labels.

## Notes

Do not modify training code during this audit unless a blocking issue prevents
reading or validating the baseline. Clean up generated cache/temp files before
completion.
