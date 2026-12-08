---
name: tethering-small-units
description: User works over phone tethering with intermittent disconnects; long tasks must be split into committed stages
metadata:
  node_type: memory
  type: user
  originSessionId: d83d53f6-4fbf-4efa-88df-4060068b51df
  modified: 2026-10-19T01:26:27.335Z
---

The user develops over phone tethering and sometimes has to unplug the phone (stated 2026-10-19).

**Why:** a dropped connection stops the session mid-task; work after the last commit may be half-done.
**How to apply:** split long requests into stages, run tests and commit after each stage, so an interruption loses at most one stage. When resuming, check `git status`/`git log` first. Related: [[kis-account-pending]]
