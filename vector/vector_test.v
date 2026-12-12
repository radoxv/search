module vector

import base.context as bctx
import base.errors
import codec
import collections.bitset
import kernels.random
import math
import storage

fn make_flat_cfg(dim int, metric MetricKind, tie TieBreakPolicy, budget u64) FlatConfig {
	return FlatConfig{
		dim:                 dim
		metric:              metric
		fp_mode:             .strict
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           tie
		max_vectors:         128
		max_containers:      16
		memory_budget_bytes: budget
		checksum:            .crc32c
	}
}

fn make_hnsw_cfg(dim int, metric MetricKind, budget u64) HnswConfig {
	return HnswConfig{
		dim:                 dim
		metric:              metric
		fp_mode:             .strict
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		neighbor_select:     .heuristic
		m:                   8
		ef_construction:     32
		max_levels:          8
		max_vectors:         128
		max_slots:           256
		max_containers:      16
		memory_budget_bytes: budget
		seed:                random.Seed{
			lo: u64(11)
			hi: u64(22)
		}
		rng_algo:            .pcg32_v1
		checksum:            .crc32c
	}
}

fn make_mem_store() !storage.Store {
	return storage.open_memory(storage.StoreConfig{
		page_size:             4096
		max_pages:             128
		max_wal_record_bytes:  65536
		max_wal_bytes:         262144
		max_keys:              64
		max_versions_per_key:  16
		max_active_snapshots:  8
		max_active_txs:        8
		max_savepoints_per_tx: 4
		max_key_bytes:         64
		max_value_bytes:       65536
		max_scan_rows:         64
		durability:            .memory_only
		checksum:              .crc32c
		recovery:              .truncate_corrupt_tail
		conflict_policy:       .first_committer_wins
		zero_on_free:          true
	})
}

fn test_metrics_and_normalization() ! {
	m_l2 := Metric{
		kind:      .l2
		fp_mode:   .strict
		zero_norm: .reject
	}
	m_l2sq := Metric{
		kind:      .l2_squared
		fp_mode:   .approx
		zero_norm: .reject
	}
	m_cos := Metric{
		kind:      .cosine
		fp_mode:   .strict
		zero_norm: .reject
	}
	m_cos_max := Metric{
		kind:      .cosine
		fp_mode:   .approx
		zero_norm: .max_distance
	}
	m_dot := Metric{
		kind:      .dot_product
		fp_mode:   .strict
		zero_norm: .reject
	}

	a := [3.0, 4.0]
	b := [0.0, 0.0]
	c := [1.0, 0.0]
	d := [0.0, 1.0]
	e := [-1.0, 0.0]
	f := [2.0, 3.0]
	defer {
		unsafe {
			a.free()
			b.free()
			c.free()
			d.free()
			e.free()
			f.free()
		}
	}

	assert math.abs(m_l2.distance(a, b)! - 5.0) < 1e-12
	assert math.abs(m_l2sq.distance(a, b)! - 25.0) < 1e-12
	assert math.abs(m_cos.distance(c, d)! - 1.0) < 1e-12
	assert math.abs(m_cos.distance(c, e)! - 2.0) < 1e-12
	assert math.abs(m_dot.distance(a, f)! - (-18.0)) < 1e-12

	// Zero-norm handling
	assert math.abs(m_cos_max.distance(c, b)! - 2.0) < 1e-12
	if _ := m_cos.distance(c, b) {
		assert false, 'expected zero-norm reject'
	} else {
		assert errors.code_of(err) == err_zero_norm
		errors.destroy_error(err)
	}

	// Scaled L2 overflow/underflow safety
	big_a := [1e200, 0.0]
	big_b := [0.0, 0.0]
	tiny_a := [1e-200, 0.0]
	defer {
		unsafe {
			big_a.free()
			big_b.free()
			tiny_a.free()
		}
	}
	assert math.abs(m_l2.distance(big_a, big_b)! - 1e200) <= 1e186
	assert math.abs(m_l2.distance(tiny_a, big_b)! - 1e-200) <= 1e-214

	// NaN/Inf & dim mismatch
	nan_v := [math.nan(), 1.0]
	short_v := [1.0]
	defer {
		unsafe {
			nan_v.free()
			short_v.free()
		}
	}
	if _ := m_l2.distance(a, nan_v) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	if _ := m_l2.distance(a, short_v) {
		assert false
	} else {
		assert errors.code_of(err) == err_dim_mismatch
		errors.destroy_error(err)
	}

	// Invalid Metric configs
	bad_m1 := Metric{}
	if _ := bad_m1.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}
	bad_m2 := Metric{
		kind:      .l2
		fp_mode:   .strict
		zero_norm: .max_distance
	}
	if _ := bad_m2.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	// normalize_into
	mut dst := [9.0, 9.0]
	defer {
		unsafe { dst.free() }
	}
	n0 := normalize_into(a, mut dst, .reject)!
	assert math.abs(n0 - 5.0) < 1e-12
	assert math.abs(dst[0] - 0.6) < 1e-12
	assert math.abs(dst[1] - 0.8) < 1e-12

	// Reject zero-norm without touching dst
	dst[0] = 7.0
	dst[1] = 8.0
	if _ := normalize_into(b, mut dst, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_zero_norm
		errors.destroy_error(err)
	}
	assert dst[0] == 7.0 && dst[1] == 8.0

	nz := normalize_into(b, mut dst, .max_distance)!
	assert nz == 0.0
	assert dst[0] == 0.0 && dst[1] == 0.0
}

fn test_compare_neighbors_and_search_result() ! {
	a := Neighbor{
		id:       5
		distance: -0.0
	}
	b := Neighbor{
		id:       2
		distance: 0.0
	}
	assert compare_neighbors(a, b, .id_asc)! == 1
	assert compare_neighbors(a, b, .id_desc)! == -1
	assert compare_neighbors(a, a, .id_asc)! == 0

	arr := [b, a]
	defer {
		unsafe { arr.free() }
	}
	mut sr := new_search_result(arr, 10)!
	assert sr.is_valid()
	assert sr.len() == 2
	assert sr.visited_nodes() == 10
	assert sr.at(0)!.id == 2
	assert sr.neighbors_view().len == 2
	if _ := sr.at(2) {
		assert false
	} else {
		assert errors.code_of(err) == err_not_found
		errors.destroy_error(err)
	}
	sr.destroy()
	sr.destroy()
	assert !sr.is_valid()
	assert sr.len() == 0
}

fn run_flat_filtered_check(ctx &bctx.Context, idx &FlatIndex, allow &bitset.Bitmap, q []f64) ! {
	mut fres := idx.nearest_filtered(ctx, q, 2, allow)!
	assert fres.len() == 2
	assert fres.at(0)!.id == 2
	assert fres.at(1)!.id == 5
	fres.destroy()
}

fn populate_two_five(mut allow bitset.Bitmap) ! {
	_ = allow.add(2)!
	_ = allow.add(5)!
}

fn test_flat_index_crud_two_phase_filter_and_codec() ! {
	ctx := bctx.background()
	mut idx := new_flat_index(make_flat_cfg(2, .l2, .id_asc, 65536))!
	v1 := [1.0, 0.0]
	v2 := [0.0, 1.0]
	v3 := [3.0, 4.0]
	v4 := [0.1, 0.1]
	q := [0.0, 0.0]
	defer {
		unsafe {
			v1.free()
			v2.free()
			v3.free()
			v4.free()
			q.free()
		}
	}

	idx.add(5, v1)!
	idx.add(2, v2)!
	idx.add(1, v4)!
	assert idx.len() == 3
	assert idx.dim() == 2
	assert idx.contains(5)
	assert !idx.contains(99)

	// Duplicate add atomic
	if _ := idx.add(5, v3) {
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_id
		errors.destroy_error(err)
	}
	mut got := [0.0, 0.0]
	defer {
		unsafe { got.free() }
	}
	idx.get_vector_into(5, mut got)!
	assert got[0] == 1.0 && got[1] == 0.0

	// Two-phase prepare + abort leaves state unchanged
	mut p_abort := idx.prepare_add(9, v3)!
	assert p_abort.is_valid()
	idx.abort_prepared(mut p_abort)
	idx.abort_prepared(mut p_abort)
	assert !p_abort.is_valid()
	assert !idx.contains(9)
	assert idx.len() == 3

	// Two-phase prepare_upsert + commit_prepared
	mut p_up := idx.prepare_upsert(1, v3)!
	idx.commit_prepared(mut p_up)!
	idx.get_vector_into(1, mut got)!
	assert got[0] == 3.0 && got[1] == 4.0

	// Filtered search + nearest_into
	mut allow := bitset.new_bitmap(bitset.BitmapConfig{
		max_containers: 8
	})!
	populate_two_five(mut allow)!
	run_flat_filtered_check(&ctx, &idx, &allow, q)!
	allow.destroy()

	// Uninitialized bitmap rejected
	empty_bm := bitset.Bitmap{}
	if mut r := idx.nearest_filtered(&ctx, q, 2, &empty_bm) {
		r.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}

	mut dst_n := []Neighbor{len: 2, cap: 2}
	defer {
		unsafe { dst_n.free() }
	}
	written := idx.nearest_into(&ctx, q, mut dst_n)!
	assert written == 2
	assert dst_n[0].id == 2 && dst_n[1].id == 5

	// Remove (swap-remove)
	rm := idx.remove(2)!
	assert rm.removed
	assert !idx.contains(2)
	assert idx.len() == 2
	rm2 := idx.remove(2)!
	assert !rm2.removed

	// Storage round-trip + corruption
	mut st := make_mem_store()!
	defer {
		st.destroy()
	}
	key := [u8(`f`), `l`, `a`, `t`]
	defer {
		unsafe { key.free() }
	}
	ts := idx.save_to_store(&ctx, mut st, key, .memory_only)!
	assert ts > 0
	mut idx2 := load_flat_from_store(&ctx, mut st, key, make_flat_cfg(2, .l2, .id_asc, 65536))!
	assert idx2.len() == 2
	assert idx2.contains(5) && idx2.contains(1)
	idx2.destroy()

	mut raw := idx.encode_bytes()!
	raw[raw.len - 1] ^= u8(0xff)
	if mut bad := decode_flat_bytes(raw, make_flat_cfg(2, .l2, .id_asc, 65536)) {
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt
		errors.destroy_error(err)
	}
	unsafe { raw.free() }

	// Close idempotency
	idx.close()!
	idx.close()!
	if _ := idx.add(10, v1) {
		assert false
	} else {
		assert errors.code_of(err) == err_closed
		errors.destroy_error(err)
	}
	idx.destroy()
}

fn test_hnsw_tombstones_readd_entry_delete_compact_and_codec() ! {
	ctx := bctx.background()
	mut cfg := make_hnsw_cfg(4, .l2, 262144)
	mut idx := new_hnsw_index(cfg)!

	mut rng := random.seeded(random.seed_from_u64(99), .pcg32_v1)!
	mut vec := []f64{len: 4, cap: 4}
	defer {
		unsafe { vec.free() }
	}
	for id := u32(1); id <= 40; id++ {
		for d in 0 .. 4 {
			vec[d] = rng.uniform_f64(-1.0, 1.0)!
		}
		idx.add(id, vec)!
	}
	assert idx.len() == 40

	// Delete entry-point (and 19 others -> 20 tombstones)
	for id := u32(1); id <= 20; id++ {
		rm := idx.remove(id)!
		assert rm.removed
	}
	assert idx.len() == 20
	assert idx.tombstone_count() == 20

	// Re-add previously deleted id = 5 into fresh physical slot
	readd_v := [0.25, 0.25, 0.25, 0.25]
	defer {
		unsafe { readd_v.free() }
	}
	idx.add(5, readd_v)!
	assert idx.contains(5)
	assert idx.len() == 21
	mut got := [0.0, 0.0, 0.0, 0.0]
	defer {
		unsafe { got.free() }
	}
	idx.get_vector_into(5, mut got)!
	assert got[0] == 0.25

	// Search still finds re-added 5 cleanly
	mut res := idx.nearest(&ctx, readd_v, 5, HnswSearchOptions{ ef_search: 16 })!
	assert res.len() == 5
	assert res.at(0)!.id == 5
	res.destroy()

	// Canceled context on compact leaves graph untouched
	mut bg := bctx.background()
	mut cctx, mut cancel := bctx.with_cancel(mut bg, bctx.ContextOptions{
		max_callbacks: 4
		max_children:  4
	})!
	cancel.cancel()
	if _ := idx.compact(&cctx) {
		assert false
	} else {
		assert errors.code_of(err) == err_canceled
		errors.destroy_error(err)
	}
	cancel.close()
	cctx.destroy()
	assert idx.tombstone_count() == 20

	// Compact reclaims 20 tombstones
	reclaimed := idx.compact(&ctx)!
	assert reclaimed == 20
	assert idx.tombstone_count() == 0
	assert idx.len() == 21
	assert idx.contains(5)

	// Storage round-trip + corrupt SHNS
	mut st := make_mem_store()!
	defer {
		st.destroy()
	}
	key := [u8(`h`), `n`, `s`, `w`]
	defer {
		unsafe { key.free() }
	}
	_ = idx.save_to_store(&ctx, mut st, key, .memory_only)!
	mut idx2 := load_hnsw_from_store(&ctx, mut st, key, cfg)!
	mut res2 := idx2.nearest(&ctx, readd_v, 5, HnswSearchOptions{ ef_search: 16 })!
	assert res2.at(0)!.id == 5
	res2.destroy()
	idx2.destroy()

	mut raw := idx.encode_bytes()!
	raw[20] ^= u8(0x01)
	if mut bad := decode_hnsw_bytes(raw, cfg) {
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt
		errors.destroy_error(err)
	}
	unsafe { raw.free() }

	// All-tombstoned search returns empty
	for id := u32(1); id <= 40; id++ {
		_ = idx.remove(id)!
	}
	assert idx.len() == 0
	mut empty_res := idx.nearest(&ctx, readd_v, 5, HnswSearchOptions{ ef_search: 16 })!
	assert empty_res.len() == 0
	empty_res.destroy()
	idx.destroy()
}

fn hnsw_worker_write(h_in HnswIndex, start_id u32, count u32) {
	mut h := h_in
	defer {
		h.destroy()
	}
	mut v := [0.0, 0.0, 0.0, 0.0]
	defer {
		unsafe { v.free() }
	}
	for i := u32(0); i < count; i++ {
		id := start_id + i
		v[0] = f64(id) * 0.1
		v[1] = f64(id % 7) * 0.2
		v[2] = 0.5
		v[3] = 1.0
		h.upsert(id, v) or { errors.destroy_error(err) }
	}
}

fn hnsw_worker_read(h_in HnswIndex, iters int) {
	mut h := h_in
	defer {
		h.destroy()
	}
	ctx := bctx.background()
	q := [1.0, 0.5, 0.5, 1.0]
	defer {
		unsafe { q.free() }
	}
	for _ in 0 .. iters {
		if mut r := h.nearest(&ctx, q, 4, HnswSearchOptions{ ef_search: 16 }) {
			r.destroy()
		} else {
			errors.destroy_error(err)
		}
		_ = h.stats()
	}
}

fn hnsw_worker_close(h_in HnswIndex) {
	mut h := h_in
	defer {
		h.destroy()
	}
	h.close() or { errors.destroy_error(err) }
}

fn run_hnsw_tsan_workers(w1 HnswIndex, w2 HnswIndex, r1 HnswIndex, r2 HnswIndex) {
	t1 := spawn hnsw_worker_write(w1, 10, 30)
	t2 := spawn hnsw_worker_write(w2, 100, 30)
	t3 := spawn hnsw_worker_read(r1, 40)
	t4 := spawn hnsw_worker_read(r2, 40)
	t1.wait()
	t2.wait()
	t3.wait()
	t4.wait()
}

fn run_hnsw_tsan_close_race(wc HnswIndex, rr HnswIndex, ww HnswIndex) {
	tc := spawn hnsw_worker_close(wc)
	tr := spawn hnsw_worker_read(rr, 25)
	tw := spawn hnsw_worker_write(ww, 200, 20)
	tc.wait()
	tr.wait()
	tw.wait()
}

fn test_hnsw_multithreaded_tsan_concurrency_and_close_race() ! {
	mut idx := new_hnsw_index(make_hnsw_cfg(4, .l2, 1048576))!
	seed_v := [0.1, 0.2, 0.3, 0.4]
	defer {
		unsafe { seed_v.free() }
	}
	idx.add(1, seed_v)!

	w1 := idx.clone_handle()!
	w2 := idx.clone_handle()!
	r1 := idx.clone_handle()!
	r2 := idx.clone_handle()!
	run_hnsw_tsan_workers(w1, w2, r1, r2)

	assert idx.len() == 61

	// Concurrent close() race with readers/writers
	wc := idx.clone_handle()!
	rr := idx.clone_handle()!
	ww := idx.clone_handle()!
	run_hnsw_tsan_close_race(wc, rr, ww)

	// All cloned handles now observe closed state
	ctx := bctx.background()
	if mut res := idx.nearest(&ctx, seed_v, 1, HnswSearchOptions{ ef_search: 4 }) {
		res.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_closed
		errors.destroy_error(err)
	}
	idx.destroy()
}

fn test_flat_index_single_aggregate_lease_past_65536() ! {
	mut cfg := make_flat_cfg(1, .l2, .id_asc, 16 * 1024 * 1024)
	cfg = FlatConfig{
		...cfg
		max_vectors: 70000
	}
	mut idx := new_flat_index(cfg)!
	defer {
		idx.destroy()
	}
	mut v := [0.0]
	defer {
		unsafe { v.free() }
	}
	for i in 0 .. 66000 {
		v[0] = f64(i)
		idx.add(VectorId(i + 1), v)!
	}
	assert idx.len() == 66000
	assert idx.state.budget.active_leases() == 1
	assert idx.stats().memory_used_bytes == u64(66000) * flat_entry_bytes(1)

	for i in 0 .. 1000 {
		rm := idx.remove(VectorId(i + 1))!
		assert rm.removed
	}
	assert idx.len() == 65000
	assert idx.state.budget.active_leases() == 1
	assert idx.stats().memory_used_bytes == u64(65000) * flat_entry_bytes(1)
}

fn run_all_tombstoned_case(ctx &bctx.Context, max_lvls int) ! {
	mut cfg := make_hnsw_cfg(2, .l2, 262144)
	cfg = HnswConfig{
		...cfg
		max_levels: max_lvls
	}
	mut idx := new_hnsw_index(cfg)!
	defer {
		idx.destroy()
	}
	v1 := [1.0, 0.0]
	v2 := [2.0, 0.0]
	v3 := [3.0, 0.0]
	q := [2.5, 0.0]
	defer {
		unsafe {
			v1.free()
			v2.free()
			v3.free()
			q.free()
		}
	}
	idx.add(1, v1)!
	rm := idx.remove(1)!
	assert rm.removed
	assert idx.len() == 0

	idx.add(2, v2)!
	idx.add(3, v3)!
	mut res := idx.nearest(ctx, q, 2, HnswSearchOptions{ ef_search: 8 })!
	defer {
		res.destroy()
	}
	assert res.len() == 2
	id0 := res.at(0)!.id
	id1 := res.at(1)!.id
	assert (id0 == 2 && id1 == 3) || (id0 == 3 && id1 == 2)
}

fn test_hnsw_all_tombstoned_and_single_node_upsert() ! {
	ctx := bctx.background()
	for max_lvls in [1, 8] {
		run_all_tombstoned_case(&ctx, max_lvls)!
	}

	mut s_idx := new_hnsw_index(make_hnsw_cfg(2, .l2, 262144))!
	defer {
		s_idx.destroy()
	}
	v_init := [0.0, 0.0]
	v_new := [5.0, 5.0]
	defer {
		unsafe {
			v_init.free()
			v_new.free()
		}
	}
	s_idx.add(1, v_init)!
	s_idx.upsert(1, v_new)!
	mut s_res := s_idx.nearest(&ctx, v_new, 1, HnswSearchOptions{ ef_search: 4 })!
	defer {
		s_res.destroy()
	}
	assert s_res.len() == 1
	assert s_res.at(0)!.id == 1
	assert math.abs(s_res.at(0)!.distance) < 1e-12
}

fn test_flat_roaring_container_preflight_atomic() ! {
	mut cfg := make_flat_cfg(2, .l2, .id_asc, 65536)
	cfg = FlatConfig{
		...cfg
		max_containers: 1
	}
	mut idx := new_flat_index(cfg)!
	defer {
		idx.destroy()
	}
	v1 := [1.0, 0.0]
	v2 := [2.0, 0.0]
	defer {
		unsafe {
			v1.free()
			v2.free()
		}
	}
	idx.add(1, v1)!
	if mut p := idx.prepare_add(70000, v2) {
		p.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	if _ := idx.add(70000, v2) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert idx.len() == 1
	assert !idx.contains(70000)
}

fn test_hnsw_distance_overflow_commit_atomic() ! {
	mut idx := new_hnsw_index(make_hnsw_cfg(2, .l2_squared, 262144))!
	defer {
		idx.destroy()
	}
	v1 := [0.0, 0.0]
	v_huge := [1e200, 1e200]
	defer {
		unsafe {
			v1.free()
			v_huge.free()
		}
	}
	idx.add(1, v1)!
	used_before := idx.stats().memory_used_bytes
	if _ := idx.add(2, v_huge) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert idx.len() == 1
	assert !idx.contains(2)
	assert idx.stats().total_slots == 1
	assert idx.stats().memory_used_bytes == used_before
}

fn rewrap_corrupt_payload(payload []u8) ![]u8 {
	return wrap_payload_in_frame(payload)
}

fn test_codec_structural_and_norm_validation() ! {
	// 1. SHNS payload where layer-1 edge points to a level-0 neighbor (CRC32C-valid).
	cfg_h := make_hnsw_cfg(2, .l2, 262144)
	mut p_edge := []u8{len: 36 + 2 * (9 + 16) + 3 * 4 + 4, cap: 128}
	defer {
		unsafe { p_edge.free() }
	}
	p_edge[0] = hnsw_magic[0]
	p_edge[1] = hnsw_magic[1]
	p_edge[2] = hnsw_magic[2]
	p_edge[3] = hnsw_magic[3]
	put_u16_le(mut p_edge, 4, vector_format_version)
	put_u32_le(mut p_edge, 6, u32(cfg_h.dim))
	p_edge[10] = u8(cfg_h.metric)
	p_edge[11] = u8(cfg_h.fp_mode)
	p_edge[12] = u8(cfg_h.normalize)
	p_edge[13] = u8(cfg_h.zero_norm)
	p_edge[14] = u8(cfg_h.tie_break)
	p_edge[15] = u8(cfg_h.neighbor_select)
	put_u32_le(mut p_edge, 16, u32(cfg_h.m))
	put_u32_le(mut p_edge, 20, u32(cfg_h.max_levels))
	put_u32_le(mut p_edge, 24, 2) // total_slots = 2
	put_i32_le(mut p_edge, 28, 0) // entry_slot = 0
	put_i32_le(mut p_edge, 32, 1) // max_level = 1
	mut pos := 36
	// Slot 0: id=1, tomb=0, lvl=1, vec=[0,0], l0: deg=0, l1: deg=1, nb=1 (level-0!)
	put_u32_le(mut p_edge, pos, 1)
	pos += 4
	p_edge[pos] = 0
	pos++
	put_i32_le(mut p_edge, pos, 1)
	pos += 4
	pos += 16 // vec [0.0, 0.0]
	put_u32_le(mut p_edge, pos, 0) // l0 deg=0
	pos += 4
	put_u32_le(mut p_edge, pos, 1) // l1 deg=1
	pos += 4
	put_u32_le(mut p_edge, pos, 1) // nb=1 (which is lvl=0!)
	pos += 4
	// Slot 1: id=2, tomb=0, lvl=0, vec=[1,0], l0: deg=0
	put_u32_le(mut p_edge, pos, 2)
	pos += 4
	p_edge[pos] = 0
	pos++
	put_i32_le(mut p_edge, pos, 0)
	pos += 4
	put_u64_le(mut p_edge, pos, math.f64_bits(1.0))
	pos += 16
	put_u32_le(mut p_edge, pos, 0) // l0 deg=0
	pos += 4
	assert pos == p_edge.len

	frame_edge := rewrap_corrupt_payload(p_edge)!
	defer {
		unsafe { frame_edge.free() }
	}
	if mut bad := decode_hnsw_bytes(frame_edge, cfg_h) {
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt
		errors.destroy_error(err)
	}

	// 2. SHNS payload where entry_slot level != max_level (CRC32C-valid).
	mut p_entry := p_edge.clone()
	defer {
		unsafe { p_entry.free() }
	}
	// Fix slot 0 l1 deg=0 (4 bytes shorter) or simpler: set entry_slot = 1 (lvl=0) while max_level = 1 and fix nb=0
	put_i32_le(mut p_entry, 28, 1) // entry_slot = 1 (lvl=0 != max_level=1)
	put_u32_le(mut p_entry, 36 + 9 + 16 + 8, 0) // l1 nb=0 (valid level 1)
	frame_entry := rewrap_corrupt_payload(p_entry)!
	defer {
		unsafe { frame_entry.free() }
	}
	if mut bad := decode_hnsw_bytes(frame_entry, cfg_h) {
		bad.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt
		errors.destroy_error(err)
	}

	// 3. SVFL & SHNS non-unit vector under .l2_normalize (CRC32C-valid).
	mut cfg_fn := make_flat_cfg(2, .cosine, .id_asc, 65536)
	cfg_fn = FlatConfig{
		...cfg_fn
		normalize: .l2_normalize
	}
	mut f_norm := new_flat_index(cfg_fn)!
	v_unit := [1.0, 0.0]
	defer {
		unsafe { v_unit.free() }
	}
	f_norm.add(1, v_unit)!
	raw_f := f_norm.encode_bytes()!
	f_norm.destroy()
	defer {
		unsafe { raw_f.free() }
	}
	fr_f, _ := codec.decode_frame(raw_f, .crc32c, vector_codec_limits(u64(raw_f.len)))!
	mut mut_f := []u8{len: fr_f.payload.len, cap: fr_f.payload.len}
	defer {
		unsafe { mut_f.free() }
	}
	for i in 0 .. fr_f.payload.len {
		mut_f[i] = fr_f.payload[i]
	}
	put_u64_le(mut mut_f, 19 + 4, math.f64_bits(5.0)) // norm = 5.0 != 1.0
	bad_f := rewrap_corrupt_payload(mut_f)!
	defer {
		unsafe { bad_f.free() }
	}
	if mut bf := decode_flat_bytes(bad_f, cfg_fn) {
		bf.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt
		errors.destroy_error(err)
	}

	mut cfg_hn := make_hnsw_cfg(2, .cosine, 262144)
	cfg_hn = HnswConfig{
		...cfg_hn
		normalize: .l2_normalize
	}
	mut h_norm := new_hnsw_index(cfg_hn)!
	h_norm.add(1, v_unit)!
	raw_h := h_norm.encode_bytes()!
	h_norm.destroy()
	defer {
		unsafe { raw_h.free() }
	}
	fr_h, _ := codec.decode_frame(raw_h, .crc32c, vector_codec_limits(u64(raw_h.len)))!
	mut mut_h := []u8{len: fr_h.payload.len, cap: fr_h.payload.len}
	defer {
		unsafe { mut_h.free() }
	}
	for i in 0 .. fr_h.payload.len {
		mut_h[i] = fr_h.payload[i]
	}
	put_u64_le(mut mut_h, 36 + 9, math.f64_bits(5.0)) // norm = 5.0 != 1.0
	bad_h := rewrap_corrupt_payload(mut_h)!
	defer {
		unsafe { bad_h.free() }
	}
	if mut bh := decode_hnsw_bytes(bad_h, cfg_hn) {
		bh.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_corrupt
		errors.destroy_error(err)
	}
}

fn test_closed_hnsw_clone_handle_and_max_u32_id() ! {
	ctx := bctx.background()
	cfg_h := make_hnsw_cfg(2, .l2, 262144)
	mut h := new_hnsw_index(cfg_h)!
	defer {
		h.destroy()
	}
	v_hi := [3.0, 4.0]
	defer {
		unsafe { v_hi.free() }
	}
	max_id := VectorId(max_u32)
	h.add(max_id, v_hi)!
	assert h.contains(max_id)
	mut res_h := h.nearest(&ctx, v_hi, 1, HnswSearchOptions{ ef_search: 4 })!
	assert res_h.len() == 1 && res_h.at(0)!.id == max_id
	res_h.destroy()

	raw_h := h.encode_bytes()!
	defer {
		unsafe { raw_h.free() }
	}
	mut h2 := decode_hnsw_bytes(raw_h, cfg_h)!
	defer {
		h2.destroy()
	}
	assert h2.contains(max_id)
	rm_h := h2.remove(max_id)!
	assert rm_h.removed && !h2.contains(max_id)

	// Closing HnswIndex must reject subsequent clone_handle() with err_closed.
	h.close()!
	if mut cl := h.clone_handle() {
		cl.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_closed
		errors.destroy_error(err)
	}

	// FlatIndex max_u32 boundary.
	cfg_f := make_flat_cfg(2, .l2, .id_asc, 65536)
	mut f := new_flat_index(cfg_f)!
	defer {
		f.destroy()
	}
	f.add(max_id, v_hi)!
	mut res_f := f.nearest(&ctx, v_hi, 1)!
	assert res_f.len() == 1 && res_f.at(0)!.id == max_id
	res_f.destroy()
	rm_f := f.remove(max_id)!
	assert rm_f.removed && !f.contains(max_id)
}
