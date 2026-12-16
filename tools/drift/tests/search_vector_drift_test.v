module main

import base.context as bctx
import base.errors
import collections.bitset
import drift_v
import kernels.random
import math
import search.vector
import storage
import x.json2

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

fn drift_flat_cfg(dim int, tie vector.TieBreakPolicy, budget u64) vector.FlatConfig {
	return vector.FlatConfig{
		dim:                 dim
		metric:              .l2
		fp_mode:             .strict
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           tie
		max_vectors:         512
		max_containers:      16
		memory_budget_bytes: budget
		checksum:            .crc32c
	}
}

fn drift_hnsw_cfg(dim int, m int, ef_c int, max_vecs int, max_slots int, budget u64, seed random.Seed) vector.HnswConfig {
	return vector.HnswConfig{
		dim:                 dim
		metric:              .l2
		fp_mode:             .strict
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		neighbor_select:     .heuristic
		m:                   m
		ef_construction:     ef_c
		max_levels:          8
		max_vectors:         max_vecs
		max_slots:           max_slots
		max_containers:      16
		memory_budget_bytes: budget
		seed:                seed
		rng_algo:            .pcg32_v1
		checksum:            .crc32c
	}
}

fn gen_clustered_vecs(n int, dim int, clusters int, seed random.Seed) ![]f64 {
	mut rng := random.seeded(seed, .pcg32_v1)!
	mut centers := []f64{len: clusters * dim, cap: clusters * dim}
	defer {
		unsafe { centers.free() }
	}
	for i in 0 .. clusters * dim {
		centers[i] = rng.uniform_f64(-10.0, 10.0)!
	}
	mut vecs := []f64{len: n * dim, cap: n * dim}
	for i in 0 .. n {
		c := i % clusters
		cbase := c * dim
		vbase := i * dim
		for d in 0 .. dim {
			vecs[vbase + d] = centers[cbase + d] + rng.normal(0.0, 0.35)!
		}
	}
	return vecs
}

fn populate_allow_two_four(mut allow bitset.Bitmap) ! {
	_ = allow.add(2)!
	_ = allow.add(4)!
}

fn populate_allow_even(mut allow bitset.Bitmap, n int) ! {
	for i := 1; i <= n; i++ {
		if i % 2 == 0 {
			_ = allow.add(u32(i))!
		}
	}
}

fn check_hnsw_filtered_drift(ctx &bctx.Context, flat &vector.FlatIndex, hnsw &vector.HnswIndex, allow &bitset.Bitmap, q []f64, k int) !(int, bool, bool) {
	mut ef := flat.nearest_filtered(ctx, q, k, allow)!
	mut ah := hnsw.nearest_filtered(ctx, q, k, allow, vector.HnswSearchOptions{ ef_search: 24 })!
	mut all_allowed := true
	for nb in ah.neighbors_view() {
		if !allow.contains(u32(nb.id)) {
			all_allowed = false
			break
		}
	}
	rec := vector.recall_at_k(ah.neighbors_view(), ef.neighbors_view(), k)!
	cnt := ah.len()
	ef.destroy()
	ah.destroy()
	return cnt, all_allowed, rec >= 0.80
}

fn run_vector_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	bg := bctx.background()
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut int_sec := i64(0)
	mut int_tert := i64(0)
	mut bool_out := false
	mut bool_sec := false
	mut text_out := ''
	mut items_out := []json2.Any{}

	match op {
		'metric_exact' {
			m_l2 := vector.Metric{ kind: .l2, fp_mode: .strict, zero_norm: .reject }
			m_l2sq := vector.Metric{ kind: .l2_squared, fp_mode: .strict, zero_norm: .reject }
			m_cos := vector.Metric{ kind: .cosine, fp_mode: .strict, zero_norm: .reject }
			m_dot := vector.Metric{ kind: .dot_product, fp_mode: .strict, zero_norm: .reject }
			a := [3.0, 4.0]
			z := [0.0, 0.0]
			u1 := [1.0, 0.0]
			u2 := [0.0, 1.0]
			u3 := [-1.0, 0.0]
			d1 := [2.0, 3.0]
			d2 := [4.0, 1.0]
			dl2 := m_l2.distance(a, z)!
			dl2sq := m_l2sq.distance(a, z)!
			dcos_orth := m_cos.distance(u1, u2)!
			dcos_anti := m_cos.distance(u1, u3)!
			ddot := m_dot.distance(d1, d2)!
			unsafe {
				a.free()
				z.free()
				u1.free()
				u2.free()
				u3.free()
				d1.free()
				d2.free()
			}
			int_out = i64(math.round(dl2))
			bool_out = math.abs(dl2 - 5.0) < 1e-12 && math.abs(dl2sq - 25.0) < 1e-12
				&& math.abs(dcos_orth - 1.0) < 1e-12 && math.abs(dcos_anti - 2.0) < 1e-12
				&& math.abs(ddot - (-11.0)) < 1e-12
		}
		'cosine_zero_norm' {
			m_max := vector.Metric{ kind: .cosine, fp_mode: .strict, zero_norm: .max_distance }
			m_rej := vector.Metric{ kind: .cosine, fp_mode: .strict, zero_norm: .reject }
			u1 := [1.0, 0.0]
			z := [0.0, 0.0]
			d_max := m_max.distance(u1, z)!
			bool_out = math.abs(d_max - 2.0) < 1e-12
			if _ := m_rej.distance(u1, z) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			unsafe {
				u1.free()
				z.free()
			}
		}
		'flat_tie_break' {
			mut idx_asc := vector.new_flat_index(drift_flat_cfg(2, .id_asc, 65536))!
			mut idx_desc := vector.new_flat_index(drift_flat_cfg(2, .id_desc, 65536))!
			v5 := [1.0, 0.0]
			v2 := [0.0, 1.0]
			q := [0.0, 0.0]
			idx_asc.add(5, v5)!
			idx_asc.add(2, v2)!
			idx_desc.add(5, v5)!
			idx_desc.add(2, v2)!
			mut r_asc := idx_asc.nearest(&bg, q, 2)!
			mut r_desc := idx_desc.nearest(&bg, q, 2)!
			items_out = []json2.Any{cap: 2}
			for nb in r_asc.neighbors_view() {
				items_out << json2.Any('${nb.id}')
			}
			text_out = '${r_desc.at(0)!.id},${r_desc.at(1)!.id}'
			bool_out = r_asc.at(0)!.id == 2 && r_asc.at(1)!.id == 5 && r_desc.at(0)!.id == 5
				&& r_desc.at(1)!.id == 2
			r_asc.destroy()
			r_desc.destroy()
			idx_asc.destroy()
			idx_desc.destroy()
			unsafe {
				v5.free()
				v2.free()
				q.free()
			}
		}
		'flat_filtered_into' {
			mut idx := vector.new_flat_index(drift_flat_cfg(2, .id_asc, 65536))!
			v1 := [0.1, 0.0]
			v2 := [1.0, 0.0]
			v4 := [2.0, 0.0]
			q := [0.0, 0.0]
			idx.add(1, v1)!
			idx.add(2, v2)!
			idx.add(4, v4)!
			mut allow := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 8 })!
			populate_allow_two_four(mut allow)!
			mut fres := idx.nearest_filtered(&bg, q, 2, &allow)!
			items_out = []json2.Any{cap: 2}
			for nb in fres.neighbors_view() {
				items_out << json2.Any('${nb.id}')
			}
			int_out = i64(fres.len())

			mut full := idx.nearest(&bg, q, 2)!
			mut dst := []vector.Neighbor{len: 2, cap: 2}
			nw := idx.nearest_into(&bg, q, mut dst)!
			bool_out = nw == 2 && dst[0].id == full.at(0)!.id && dst[1].id == full.at(1)!.id
			unsafe {
				dst.free()
				v1.free()
				v2.free()
				v4.free()
				q.free()
			}
			fres.destroy()
			full.destroy()
			allow.destroy()
			idx.destroy()
		}
		'hnsw_recall_oracle' {
			n := int(ctx.when_int(case_id, 'int_input')!)
			dim := int(ctx.when_int(case_id, 'int_arg')!)
			k := int(ctx.when_int(case_id, 'int_limit')!)
			ef_s := int(ctx.when_int(case_id, 'int_extra')!)
			vecs := gen_clustered_vecs(n, dim, 10, random.Seed{ lo: 42, hi: 7 })!
			mut flat := vector.new_flat_index(drift_flat_cfg(dim, .id_asc, 1048576))!
			mut hnsw := vector.new_hnsw_index(drift_hnsw_cfg(dim, 12, 64, n, n * 2, 2097152, random.Seed{
				lo: 42
				hi: 7
			}))!
			for i in 0 .. n {
				base := i * dim
				v := unsafe { vecs[base..base + dim] }
				flat.add(vector.VectorId(i + 1), v)!
				hnsw.add(vector.VectorId(i + 1), v)!
			}
			mut qrng := random.seeded(random.Seed{ lo: 9001, hi: 17 }, .pcg32_v1)!
			mut q := []f64{len: dim, cap: dim}
			mut total_recall := 0.0
			mut total_exact := 0
			for qi in 0 .. 5 {
				qbase := (qi * 47) * dim
				for d in 0 .. dim {
					q[d] = vecs[qbase + d] + qrng.normal(0.0, 0.25)!
				}
				mut ex := flat.nearest(&bg, q, k)!
				mut ap := hnsw.nearest(&bg, q, k, vector.HnswSearchOptions{ ef_search: ef_s })!
				if ex.len() != k {
					ex.destroy()
					ap.destroy()
					unsafe {
						q.free()
						vecs.free()
					}
					hnsw.destroy()
					flat.destroy()
					return error('expected ${k} exact neighbors, got ${ex.len()}')
				}
				total_exact += ex.len()
				total_recall += vector.recall_at_k(ap.neighbors_view(), ex.neighbors_view(), k)!
				ex.destroy()
				ap.destroy()
			}
			mean_recall := total_recall / 5.0
			int_out = i64(total_exact)
			int_sec = i64(k)
			bool_out = mean_recall >= 0.90
			unsafe {
				q.free()
				vecs.free()
			}
			hnsw.destroy()
			flat.destroy()
		}
		'hnsw_filtered_allowlist' {
			k := int(ctx.when_int(case_id, 'int_limit')!)
			n := 80
			dim := 8
			vecs := gen_clustered_vecs(n, dim, 5, random.Seed{ lo: 314, hi: 159 })!
			mut flat := vector.new_flat_index(drift_flat_cfg(dim, .id_asc, 1048576))!
			mut hnsw := vector.new_hnsw_index(drift_hnsw_cfg(dim, 12, 48, n, n * 2, 1048576, random.Seed{
				lo: 314
				hi: 159
			}))!
			for i in 0 .. n {
				base := i * dim
				v := unsafe { vecs[base..base + dim] }
				flat.add(vector.VectorId(i + 1), v)!
				hnsw.add(vector.VectorId(i + 1), v)!
			}
			mut allow := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 8 })!
			populate_allow_even(mut allow, n)!
			q := unsafe { vecs[0..dim] }
			cnt, all_ok, rec_ok := check_hnsw_filtered_drift(&bg, &flat, &hnsw, &allow, q, k)!
			int_out = i64(cnt)
			bool_out = all_ok
			bool_sec = rec_ok
			allow.destroy()
			hnsw.destroy()
			flat.destroy()
			unsafe { vecs.free() }
		}
		'hnsw_delete_and_compact' {
			n := int(ctx.when_int(case_id, 'int_input')!)
			del_n := int(ctx.when_int(case_id, 'int_arg')!)
			dim := 8
			vecs := gen_clustered_vecs(n, dim, 5, random.Seed{ lo: 314, hi: 159 })!
			mut flat := vector.new_flat_index(drift_flat_cfg(dim, .id_asc, 1048576))!
			mut hnsw := vector.new_hnsw_index(drift_hnsw_cfg(dim, 12, 48, n, n * 2, 1048576, random.Seed{
				lo: 314
				hi: 159
			}))!
			for i in 0 .. n {
				base := i * dim
				v := unsafe { vecs[base..base + dim] }
				flat.add(vector.VectorId(i + 1), v)!
				hnsw.add(vector.VectorId(i + 1), v)!
			}
			for i := 1; i <= del_n; i++ {
				_ = flat.remove(vector.VectorId(i))!
				_ = hnsw.remove(vector.VectorId(i))!
			}
			readd := unsafe { vecs[4 * dim..5 * dim] }
			flat.add(5, readd)!
			hnsw.add(5, readd)!
			mut got := []f64{len: dim, cap: dim}
			hnsw.get_vector_into(5, mut got)!
			bool_out = hnsw.contains(5) && got[0] == readd[0]
			unsafe { got.free() }

			mut ex := flat.nearest(&bg, readd, 10)!
			mut ap := hnsw.nearest(&bg, readd, 10, vector.HnswSearchOptions{ ef_search: 32 })!
			rec := vector.recall_at_k(ap.neighbors_view(), ex.neighbors_view(), 10)!
			bool_sec = rec >= 0.90
			ex.destroy()
			ap.destroy()

			reclaimed := hnsw.compact(&bg)!
			int_out = i64(reclaimed)
			int_sec = i64(hnsw.tombstone_count())
			hnsw.destroy()
			flat.destroy()
			unsafe { vecs.free() }
		}
		'dim_and_nan_atomic' {
			mut idx := vector.new_flat_index(drift_flat_cfg(2, .id_asc, 65536))!
			v1 := [1.0, 2.0]
			bad_dim := [1.0, 2.0, 3.0]
			nan_v := [math.nan(), 1.0]
			idx.add(1, v1)!
			if _ := idx.add(2, bad_dim) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			if _ := idx.add(3, nan_v) {
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			bool_out = idx.len() == 1
			idx.destroy()
			unsafe {
				v1.free()
				bad_dim.free()
				nan_v.free()
			}
		}
		'dup_and_upsert' {
			mut idx := vector.new_flat_index(drift_flat_cfg(2, .id_asc, 65536))!
			v1 := [1.0, 2.0]
			v2 := [9.0, 8.0]
			idx.add(1, v1)!
			if _ := idx.add(1, v2) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			mut got := [0.0, 0.0]
			idx.get_vector_into(1, mut got)!
			bool_out = got[0] == 1.0 && got[1] == 2.0
			idx.upsert(1, v2)!
			idx.get_vector_into(1, mut got)!
			bool_sec = got[0] == 9.0 && got[1] == 8.0
			unsafe {
				got.free()
				v1.free()
				v2.free()
			}
			idx.destroy()
		}
		'memory_budget_atomic' {
			budget := u64(ctx.when_int(case_id, 'int_limit')!)
			mut idx := vector.new_flat_index(drift_flat_cfg(8, .id_asc, budget))!
			v1 := [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
			v2 := [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
			idx.add(1, v1)!
			if _ := idx.add(2, v2) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			bool_out = idx.len() == 1
			idx.destroy()
			unsafe {
				v1.free()
				v2.free()
			}
		}
		'hnsw_store_and_corrupt' {
			cfg := drift_hnsw_cfg(4, 8, 32, 64, 128, 262144, random.Seed{ lo: 7, hi: 9 })
			mut idx := vector.new_hnsw_index(cfg)!
			mut v := [0.0, 0.0, 0.0, 0.0]
			for i := 1; i <= 15; i++ {
				v[0] = f64(i) * 0.5
				v[1] = f64(i % 5)
				idx.add(vector.VectorId(i), v)!
			}
			q := [2.0, 1.0, 0.0, 0.0]
			mut st := make_mem_store()!
			key := [u8(`v`), `e`, `c`]
			_ = idx.save_to_store(&bg, mut st, key, .memory_only)!
			mut idx2 := vector.load_hnsw_from_store(&bg, mut st, key, cfg)!
			mut r1 := idx.nearest(&bg, q, 5, vector.HnswSearchOptions{ ef_search: 16 })!
			mut r2 := idx2.nearest(&bg, q, 5, vector.HnswSearchOptions{ ef_search: 16 })!
			mut eq := r1.len() == 5 && r2.len() == 5
			if eq {
				for i in 0 .. 5 {
					if r1.at(i)!.id != r2.at(i)!.id {
						eq = false
						break
					}
				}
			}
			bool_out = eq
			r1.destroy()
			r2.destroy()
			idx2.destroy()
			st.destroy()
			unsafe { key.free() }

			mut raw := idx.encode_bytes()!
			raw[raw.len - 1] ^= u8(0xff)
			if mut bad := vector.decode_hnsw_bytes(raw, cfg) {
				bad.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			unsafe {
				raw.free()
				v.free()
				q.free()
			}
			idx.destroy()
		}
		'zero_unset_ef_canceled' {
			mut zflat := vector.FlatIndex{}
			q := [1.0, 0.0]
			if mut rz := zflat.nearest(&bg, q, 1) {
				rz.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			if mut bf := vector.new_flat_index(vector.FlatConfig{}) {
				bf.destroy()
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			cfg := drift_hnsw_cfg(2, 8, 32, 32, 64, 65536, random.Seed{ lo: 1, hi: 2 })
			mut hnsw := vector.new_hnsw_index(cfg)!
			hnsw.add(1, q)!
			if mut r_ef := hnsw.nearest(&bg, q, 5, vector.HnswSearchOptions{ ef_search: 2 }) {
				r_ef.destroy()
			} else {
				int_sec = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			mut bg_mut := bctx.background()
			mut cctx, mut cancel := bctx.with_cancel(mut bg_mut, bctx.ContextOptions{
				max_callbacks: 4
				max_children:  4
			})!
			cancel.cancel()
			if mut r_can := hnsw.nearest(&cctx, q, 1, vector.HnswSearchOptions{ ef_search: 4 }) {
				r_can.destroy()
			} else {
				int_tert = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			cancel.close()
			cctx.destroy()
			hnsw.destroy()
			unsafe { q.free() }
		}
		'flat_batched_bit_exact' {
			n_vecs := int(ctx.when_int(case_id, 'int_input')!)
			n_q := int(ctx.when_int(case_id, 'int_arg')!)
			k := int(ctx.when_int(case_id, 'int_limit')!)
			dim := 4
			cos_cfg := vector.FlatConfig{
				dim:                 dim
				metric:              .cosine
				fp_mode:             .approx
				normalize:           .l2_normalize
				zero_norm:           .reject
				tie_break:           .id_asc
				max_vectors:         n_vecs + 8
				max_containers:      8
				memory_budget_bytes: 262144
				checksum:            .crc32c
			}
			mut ef := vector.new_flat_index(cos_cfg)!
			q_nan := [1.0, 0.0, 0.0, 0.0, math.nan(), 0.0, 0.0, 0.0]
			q_zero := [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
			if mut r := ef.nearest_batch(&bg, q_nan, 2, k) {
				r.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			if mut r := ef.nearest_batch(&bg, q_zero, 2, k) {
				r.destroy()
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			unsafe {
				q_nan.free()
				q_zero.free()
			}
			mut rng := random.seeded(random.Seed{ lo: 64, hi: 65 }, .pcg32_v1)!
			mut v := []f64{len: dim, cap: dim}
			for i := 1; i <= n_vecs; i++ {
				for j in 0 .. dim {
					v[j] = rng.uniform_f64(-2.0, 2.0)! + 0.1
				}
				ef.add(vector.VectorId(i), v)!
			}
			unsafe { v.free() }
			mut qs := []f64{len: n_q * dim, cap: n_q * dim}
			for i in 0 .. n_q * dim {
				qs[i] = rng.uniform_f64(-2.0, 2.0)! + 0.1
			}
			mut allow := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 8 })!
			for id := 2; id <= n_vecs; id += 2 {
				_ = allow.add(u32(id))!
			}
			mut br := ef.nearest_batch(&bg, qs, n_q, k)!
			mut bfr := ef.nearest_batch_filtered(&bg, qs, n_q, k, &allow)!
			int_sec = i64(br.query_count())
			mut eq_all := br.query_count() == n_q
			mut eq_filt := bfr.query_count() == n_q
			for qi in 0 .. n_q {
				qsl := unsafe { qs[qi * dim..(qi + 1) * dim] }
				mut sr := ef.nearest(&bg, qsl, k)!
				mut sfr := ef.nearest_filtered(&bg, qsl, k, &allow)!
				bv := br.neighbors_view_at(qi)!
				sv := sr.neighbors_view()
				if bv.len != sv.len {
					eq_all = false
				} else {
					for r in 0 .. sv.len {
						if bv[r].id != sv[r].id
							|| math.f64_bits(bv[r].distance) != math.f64_bits(sv[r].distance) {
							eq_all = false
						}
					}
				}
				bfv := bfr.neighbors_view_at(qi)!
				sfv := sfr.neighbors_view()
				if bfv.len != sfv.len {
					eq_filt = false
				} else {
					for r in 0 .. sfv.len {
						if bfv[r].id != sfv[r].id
							|| math.f64_bits(bfv[r].distance) != math.f64_bits(sfv[r].distance) {
							eq_filt = false
						}
					}
				}
				sr.destroy()
				sfr.destroy()
			}
			bool_out = eq_all
			bool_sec = eq_filt
			br.destroy()
			bfr.destroy()
			allow.destroy()
			ef.destroy()
			unsafe { qs.free() }
		}
		'hnsw_adaptive_selector' {
			n_vecs := int(ctx.when_int(case_id, 'int_input')!)
			k := int(ctx.when_int(case_id, 'int_limit')!)
			dim := 4
			mut flat := vector.new_flat_index(drift_flat_cfg(dim, .id_asc, 524288))!
			mut hnsw := vector.new_hnsw_index(drift_hnsw_cfg(dim, 8, 32, n_vecs + 8, n_vecs + 16,
				1048576, random.Seed{ lo: 65, hi: 66 }))!
			mut rng := random.seeded(random.Seed{ lo: 67, hi: 68 }, .pcg32_v1)!
			mut v := []f64{len: dim, cap: dim}
			for id := 1; id <= n_vecs; id++ {
				for j in 0 .. dim {
					v[j] = rng.uniform_f64(-1.0, 1.0)!
				}
				flat.add(vector.VectorId(id), v)!
				hnsw.add(vector.VectorId(id), v)!
			}
			unsafe { v.free() }
			for id := 1; id <= 5; id++ {
				_ = flat.remove(vector.VectorId(id))!
				_ = hnsw.remove(vector.VectorId(id))!
			}
			mut sparse := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 8 })!
			for id := 1; id <= 20; id++ {
				_ = sparse.add(u32(id))!
			}
			mut dense := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 8 })!
			for id := 6; id <= n_vecs; id++ {
				_ = dense.add(u32(id))!
			}
			q := [0.2, -0.3, 0.4, -0.1]
			mut ex_sp := flat.nearest_filtered(&bg, q, k, &sparse)!
			mut ad_sp := hnsw.nearest_filtered(&bg, q, k, &sparse, vector.HnswSearchOptions{
				ef_search:              16
				filter_plan:            .adaptive
				exact_filter_threshold: 25
			})!
			mut exact_match := ad_sp.plan_used() == .exact_flat && ad_sp.len() == ex_sp.len()
				&& ad_sp.len() == k
			if exact_match {
				for i in 0 .. k {
					if ad_sp.at(i)!.id != ex_sp.at(i)!.id
						|| math.f64_bits(ad_sp.at(i)!.distance) != math.f64_bits(ex_sp.at(i)!.distance) {
						exact_match = false
					}
				}
			}
			int_sec = i64(ad_sp.len())
			bool_out = exact_match
			ex_sp.destroy()
			ad_sp.destroy()

			mut ad_dn := hnsw.nearest_filtered(&bg, q, k, &dense, vector.HnswSearchOptions{
				ef_search:              32
				filter_plan:            .adaptive
				exact_filter_threshold: 25
			})!
			bool_sec = ad_dn.plan_used() == .hnsw_graph && ad_dn.len() == k
			ad_dn.destroy()

			if mut bad := hnsw.nearest_filtered(&bg, q, k, &sparse, vector.HnswSearchOptions{
				ef_search:              16
				filter_plan:            .adaptive
				exact_filter_threshold: -1
			})
			{
				bad.destroy()
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			sparse.destroy()
			dense.destroy()
			hnsw.destroy()
			flat.destroy()
			unsafe { q.free() }
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['int_output'] = json2.Any(int_out)
	obs_map['int_secondary'] = json2.Any(int_sec)
	obs_map['int_tertiary'] = json2.Any(int_tert)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['bool_secondary'] = json2.Any(bool_sec)
	obs_map['text_output'] = json2.Any(text_out)
	obs_map['items'] = json2.Any(items_out)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			if items_out.cap > 0 {
				items_out.free()
			}
			obs.free()
			if err_code != '' {
				err_code.free()
			}
			if text_out != '' {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, []string{})
	}
}

fn test_search_vector_contract() ! {
	cases := [
		'vector-metric-l2-cosine-dot-exact',
		'vector-cosine-zero-norm-policies',
		'vector-flat-exact-nearest-and-tie-break',
		'vector-flat-filtered-and-nearest-into',
		'vector-hnsw-recall-against-flat-oracle',
		'vector-hnsw-filtered-search-strict-allowlist',
		'vector-hnsw-tombstone-delete-routing-and-compact',
		'vector-dim-mismatch-and-nan-atomic',
		'vector-duplicate-id-atomic-and-upsert',
		'vector-memory-budget-enforced-atomic',
		'vector-hnsw-store-roundtrip-and-corrupt-rejected',
		'vector-zero-value-unset-ef-and-canceled-ctx-rejected',
		'vector-flat-batched-nearest-bit-exact-and-prevalidate',
		'vector-hnsw-adaptive-filtered-selector-and-exact-parity',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'search-vector'
		test:     'tools.drift.tests.search_vector_drift_test#test_search_vector_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_vector_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
