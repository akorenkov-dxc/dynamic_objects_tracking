# Code Review — 2026-06-23

## Summary
- ✅ **Fixed**: 0 items
- ⚠️ **Open**: 0 items
- 🆕 **New**: 21 items

This is the baseline review establishing initial code quality metrics across the SLAM dynamic objects codebase.

---

## Findings

### Simplification

🆕 **NEW**: [dynamic_object_removal.py:186] — `filter()` method: condition `if self._history.maxlen and len(self._history) >= self._history.maxlen:` can be simplified; deque automatically pops when maxlen is reached, so explicit length check is redundant.

🆕 **NEW**: [objects.py:106–125] — `match_frames()` nested loop structure is O(m²) and hard to follow. The gap-based filtering is correct but could be extracted to clearer helper function. Consider: frame matching logic merits a dedicated class.

🆕 **NEW**: [statistics_static.py & statistics_dynamic.py] — `print_stats()` function duplicated identically in both files. Consolidate to single `utils/statistics.py` and import from there.

🆕 **NEW**: [utils/io_clouds.py:100–130] — `build_global_cloud()` iterates components inefficiently; uses seed-based RNG for deterministic colors but only per component_id, not globally stable. Consider seeding once at module level.

🆕 **NEW**: [segmentation.py:42–50] — `filter_clusters_keep_labels()` rebuilds label_map on every call; if called in hot loop, consider caching or vectorizing the operation entirely with `np.searchsorted()`.

### Dead Code

🆕 **NEW**: [dynamic_object_removal.py:21–23] — Commented-out default constants:
```python
# DEFAULT_TEMPORAL_VOXEL_SIZE = 0.10
# DEFAULT_WINDOW_SIZE = 5
# DEFAULT_MIN_HITS = 4
```
These duplicate active constants (lines 17–19). Remove or document why alternatives exist.

🆕 **NEW**: [dynamic_object_removal.py:85–130] — Test functions `test_reverse()` and `test_nearest_neighbor_search()` live in source file. Move to `unit_tests/` or use pytest fixtures instead. Currently pollutes module namespace.

🆕 **NEW**: [segmentation.py:95–130] — Commented-out timer blocks:
```python
# timer[9].start("Save motion map")
# timer[10].start("Save static map")
```
Remove or restore with clear rationale. Same for velocity computation (line 89: `#accumulator.compute_velocities()`).

🆕 **NEW**: [statistics_static.py:1] — Unused import `from idlelib import testing`. Remove.

🆕 **NEW**: [utils/io_clouds.py:143–158] — Function `log_objects()` and `log_object_distances()`, `log_object_min_distances()` appear unused; no calls found in codebase. Confirm dead or move to debug utilities.

### Duplication (Within File)

🆕 **NEW**: [statistics_dynamic.py:2–25 vs statistics_static.py:2–25] — Both files define identical loader functions:
- `load_pcd()` — identically implemented
- `load_pcd_with_intensity()` — identically implemented  
- `load_pcd_with_binary_labels()` — identically implemented

Extract to shared `utils/io_loaders.py`.

🆕 **NEW**: [utils/io_clouds.py:185–206] — `log_object()` function formats a lengthy debug message with repetitive f-string interpolation. Consider extracting to formatter class or template.

### Duplication (Existing Code)

🆕 **NEW**: [load_pcd defined in 3 places]
- `utils/pc_labeling.py` (implicit in context)
- `statistics_dynamic.py:5`
- `statistics_static.py:5`
- `utils/io_clouds.py` (not found but likely)

Create single canonical loader in `utils/io_loaders.py`.

🆕 **NEW**: [print_stats defined in 2 places]
- `statistics_dynamic.py:117`
- `statistics_static.py:118`

Both are identical metrics reporters. Move to `utils/statistics_utils.py`.

### Performance (CPU & Memory)

🆕 **NEW**: [objects.py:173–183] — `match_frames()` inner loop builds two KDTrees inside nested frame iteration. For N frames × M clusters: O(N² × M log M). Consider pre-building all trees outside frame loop once.

🆕 **NEW**: [dynamic_object_removal.py:28–71] — `move_dense_queries_to_points()` uses Open3D tensor API (`o3d.core.Tensor`) but converts back to numpy. Keep in one domain (numpy or tensors) throughout to avoid conversion overhead.

🆕 **NEW**: [utils/io_clouds.py:155–175] — `build_global_cloud()` concatenates arrays in loop: `all_points.append(pts)` then `np.vstack()` later. For large point clouds, this is O(n²) memory. Pre-allocate or use generator/chunked write.

🆕 **NEW**: [segmentation.py:20–28] — `iter_input_dir()` loads full PCD into memory before yielding. For large datasets, consider reading point arrays lazily or streaming chunks.

🆕 **NEW**: [utils/io_clouds.py:208–220] — `save_global_map_txt()` writes one line per point in Python loop (`f.write(line)`). Use `np.savetxt()` or bulk string write for 100× speedup on large clouds.

### Interface Audit

🆕 **NEW**: [objects.py:30–40] — `ObjectsAccumulator.__init__()` constructor has no docstring. Parameters (`max_velocity`, `frequency`, etc.) are self-evident but thresholds calculation is implicit (`self.threshold = max_velocity / frequency`).

🆕 **NEW**: [dynamic_object_removal.py:16–22] — Default constants are module-level globals. `TemporalConsistencyFilter` constructor doesn't validate that `voxel_size > 0` (actually does in `__post_init__` — good). But public API should fail fast if invalid params passed.

🆕 **NEW**: [utils/io_clouds.py:205–220] — Function signatures mix positional + keyword args unsystematically:
- `save_pcd(points, labels, path)` — positional
- `save_global_map_txt(accumulator, output_dir="")` — default kwarg
- `log_object(accumulator, object_id)` — positional

Choose consistent style or use dataclass for options.

🆕 **NEW**: [segmentation.py:42–50] — `filter_clusters_keep_labels()` returns `filtered_labels` with re-mapped IDs; contract unclear: does output always have sequential labels 0..n? Document or add assertion.

🆕 **NEW**: [segmentation.py:75] — `process_frame()` returns tuple `(points, labels, frame_id)` without type hints. Use namedtuple or dataclass for clarity.

### Error Handling & Edge Cases

🆕 **NEW**: [statistics_dynamic.py:55–65] — `load_pcd_with_intensity()` does not check if file exists; `o3d.io.read_point_cloud()` will raise but message may be cryptic. Add explicit check: `if not Path(file_path).exists(): raise FileNotFoundError(...)`.

🆕 **NEW**: [objects.py:220] — `spatial_median()` has no input validation; accepts empty arrays without error. First line `x = points.mean(axis=0)` will fail on empty array with unhelpful message. Add guard: `if len(points) == 0: raise ValueError(...)`.

🆕 **NEW**: [dynamic_object_removal.py:178–191] — `TemporalConsistencyFilter.__post_init__()` validates thresholds but only in constructor. If values modified after init (unlikely but possible), no re-validation. Consider making fields private or using property setters.

🆕 **NEW**: [utils/io_clouds.py:208–220] — `save_global_map_txt()` does not check if output_dir is writable before attempting file write. File I/O exception will fail the entire pipeline silently.

🆕 **NEW**: [statistics_static.py:118] — `print_stats()` uses `eps=1e-8` for division safety but does not validate input lengths; if `y_true` and `y_pred` mismatch (despite assert), metrics are nonsensical. Assert placement is defensive but could be replaced with explicit check + clear error.

---

## Notes

- **Baseline established**: This is the first review. All findings are exploratory and represent **opportunity areas** rather than confirmed bugs.
- **Duplication pattern**: Three statistics loaders + two print_stats functions suggest incomplete refactoring from multiple analysis branches. Priority: consolidate I/O layer.
- **Performance focus**: Object matching (KDTree in loop) and array concatenation are hot paths for large datasets (228K+ points noted in readme). Tree pre-computation could yield 2–5× speedup.
- **Testing**: Unit tests exist but test functions embedded in production code (dynamic_object_removal.py). Recommend pytest structure for clarity.
- **Code style**: Codebase is well-structured overall with clear separation (static map, object tracking, utils). Mostly consistency issues, not architectural flaws.
- **Next review**: Run after implementing duplication fixes and performance optimization. Expect to mark 8–10 items as **✅ FIXED**.

