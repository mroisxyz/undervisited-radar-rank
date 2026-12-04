# Undervisited Radar

A ranker for the make.fun Undervisited Radar task: rank Roblox games under 25,000 visits that are most likely to pass 100,000 visits within 30 days.

## I/O

- Reads input snapshots from `/input/<id>.in` (or `MAKEFUN_INPUT_DIR`).
- Writes ranked output to `/output/<id>.out` (or `MAKEFUN_OUTPUT_DIR`) as JSON: `{ "ranked": ["id", ...] }`.

## Approach

- **ET80 + GB150 rank-blend over 31 features.** Each eligible game (`visits < 25000`) is turned into 31 growth/engagement features from its 14-day `daily_visits` series and metadata. Features are robustly normalized per snapshot (median/IQR, clipped), scored by an 80-tree ExtraTrees model and a 150-tree GradientBoosting model, then blended by normalized rank.

## Kind gate

The shortlist length `k` is set by the snapshot's established-games up-share: among games with `days_since_release > 30` and 14 days of history, the fraction whose last 7 days beat their first 7 days.

| Up-share | Kind | `k` |
|---|---:|---:|
| no established games | fallback | 1 |
| `<= 0.31` | empty | 0 |
| `< 0.49` | quiet | 2 |
| `< 0.75` | normal | 4 |
| otherwise | viral | 10 |

The final ranked list is the top `k` eligible games by blended rank (capped by eligible count and 10).
