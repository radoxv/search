module main

import base.context as bctx
import base.errors
import collections.bitset
import drift_v
import kernels.random
import math
import search.quantize
import search.vector
import storage
import x.json2

fn make_pq_mem_store() !storage.Store {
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

fn drift_pq_cfg(dim int, sub int, k_sub int, budget u64, seed random.Seed) quantize.PqConfig {
	return quantize.PqConfig{
		dim:                    dim
		subspaces:              sub
		centroids_per_subspace: k_sub
		kmeans_iters:           12
		metric:                 .l2_squared
		fp_mode:                .strict
		normalize:              .raw
		zero_norm:              .reject
		tie_break:              .id_asc
		max_vectors:            512
		max_containers:         16
		memory_budget_bytes:    budget
		seed:                   seed
		rng_algo:               .pcg32_v1
		checksum:               .crc32c
	}
}

fn drift_pq_flat_cfg(dim int) vector.FlatConfig {
	return vector.FlatConfig{
		dim:                 dim
		metric:              .l2_squared
		fp_mode:             .strict
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		max_vectors:         512
		max_containers:      16
		memory_budget_bytes: 1048576
		checksum:            .crc32c
	}
}

fn gen_pq_clustered_vecs(n int, dim int, clusters int, seed random.Seed) ![]f64 {
	mut rng := random.seeded(seed, .pcg32_v1)!
	mut centers := []f64{len: clusters * dim, cap: clusters * dim}
	defer {
		unsafe { centers.free() }
	}
	for c in 0 .. clusters {
		for d in 0 .. dim {
			centers[c * dim + d] = rng.uniform_f64(-10.0, 10.0)!
		}
	}
	mut vecs := []f64{len: n * dim, cap: n * dim}
	for i in 0 .. n {
		c := i % clusters
		cbase := c * dim
		vbase := i * dim
		for d in 0 .. dim {
			vecs[vbase + d] = centers[cbase + d] + rng.normal(0.0, 0.08)!
		}
	}
	return vecs
}

fn run_quantize_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	bg := bctx.background()
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut int_sec := i64(0)
	mut bool_out := false
	mut bool_sec := false
	mut text_out := ''

	match op {
		'untrained_rejected' {
			mut q := quantize.new_quantized_index(drift_pq_cfg(4, 2, 2, 65536, random.Seed{
				lo: 1
				hi: 2
			}))!
			v := [1.0, 2.0, 3.0, 4.0]
			if _ := q.add(1, v) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			if mut nr := q.nearest(&bg, v, 1) {
				nr.destroy()
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			unsafe { v.free() }
			q.destroy()
		}
		'insufficient_samples' {
			k_sub := int(ctx.when_int(case_id, 'int_limit')!)
			mut q := quantize.new_quantized_index(drift_pq_cfg(4, 2, k_sub, 65536, random.Seed{
				lo: 1
				hi: 2
			}))!
			few := [
				0.0,
				0.0,
				0.0,
				0.0,
				1.0,
				1.0,
				1.0,
				1.0,
				2.0,
				2.0,
				2.0,
				2.0,
			]
			if _ := q.train(&bg, few) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			bool_out = q.is_trained()
			unsafe { few.free() }
			q.destroy()
		}
		'exact_centroids_and_retrain' {
			mut q := quantize.new_quantized_index(drift_pq_cfg(4, 2, 2, 65536, random.Seed{
				lo: 42
				hi: 7
			}))!
			samples := [
				1.0,
				2.0,
				3.0,
				4.0,
				10.0,
				20.0,
				30.0,
				40.0,
				1.0,
				2.0,
				30.0,
				40.0,
				10.0,
				20.0,
				3.0,
				4.0,
			]
			v := [1.0, 2.0, 3.0, 4.0]
			mut codes := [u8(0), 0]
			mut recon := [0.0, 0.0, 0.0, 0.0]
			rep := q.train(&bg, samples)!
			q.encode_into(v, mut codes)!
			q.reconstruct_into(codes, mut recon)!
			int_out = i64(math.round(rep.reconstruction_mse * 1e6))
			bool_out = q.is_trained()
			bool_sec = math.abs(recon[0] - 1.0) < 1e-12 && math.abs(recon[3] - 4.0) < 1e-12
			text_out = '${recon[0]:.1f},${recon[1]:.1f},${recon[2]:.1f},${recon[3]:.1f}'
			if _ := q.train(&bg, samples) {
			} else {
				int_sec = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			unsafe {
				samples.free()
				v.free()
				codes.free()
				recon.free()
			}
			q.destroy()
		}
		'adc_recall_oracle' {
			n := int(ctx.when_int(case_id, 'int_input')!)
			dim := int(ctx.when_int(case_id, 'int_arg')!)
			k := int(ctx.when_int(case_id, 'int_limit')!)
			vecs := gen_pq_clustered_vecs(n, dim, 16, random.Seed{ lo: 42, hi: 7 })!
			mut flat := vector.new_flat_index(drift_pq_flat_cfg(dim))!
			mut pq := quantize.new_quantized_index(drift_pq_cfg(dim, 4, 8, 1048576, random.Seed{
				lo: 42
				hi: 7
			}))!
			_ = pq.train(&bg, vecs)!
			for i in 0 .. n {
				v := unsafe { vecs[i * dim..(i + 1) * dim] }
				flat.add(vector.VectorId(i + 1), v)!
				pq.add(vector.VectorId(i + 1), v)!
			}
			mut qrng := random.seeded(random.Seed{ lo: 9001, hi: 17 }, .pcg32_v1)!
			mut q := []f64{len: dim, cap: dim}
			mut total_recall := 0.0
			mut total_oracle := 0
			for qi in 0 .. 5 {
				qbase := (qi * 31) * dim
				for d in 0 .. dim {
					q[d] = vecs[qbase + d] + qrng.normal(0.0, 0.08)!
				}
				mut ex := flat.nearest(&bg, q, k)!
				assert ex.len() == k
				total_oracle += ex.len()
				mut ap := pq.nearest(&bg, q, k)!
				total_recall += vector.recall_at_k(ap.neighbors_view(), ex.neighbors_view(), k)!
				ex.destroy()
				ap.destroy()
			}
			mean_recall := total_recall / 5.0
			int_out = i64(total_oracle)
			bool_out = mean_recall >= 0.80
			unsafe {
				q.free()
				vecs.free()
			}
			pq.destroy()
			flat.destroy()
		}
		'filtered_and_remove' {
			k := int(ctx.when_int(case_id, 'int_limit')!)
			mut pq := quantize.new_quantized_index(drift_pq_cfg(4, 2, 2, 65536, random.Seed{
				lo: 1
				hi: 2
			}))!
			samples := [
				0.0,
				0.0,
				0.0,
				0.0,
				10.0,
				10.0,
				10.0,
				10.0,
			]
			v0 := [0.0, 0.0, 0.0, 0.0]
			v1 := [10.0, 10.0, 10.0, 10.0]
			_ = pq.train(&bg, samples)!
			pq.add(1, v0)!
			pq.add(2, v0)!
			pq.add(4, v0)!
			pq.add(6, v1)!
			mut allow := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 8 })!
			_ = allow.add(2)!
			_ = allow.add(4)!
			_ = allow.add(6)!
			mut fres := pq.nearest_filtered(&bg, v0, k, &allow)!
			int_out = i64(fres.len())
			mut all_allowed := true
			for nb in fres.neighbors_view() {
				if !allow.contains(u32(nb.id)) {
					all_allowed = false
					break
				}
			}
			bool_out = all_allowed
			rm := pq.remove(4)!
			mut after_rm := pq.nearest(&bg, v0, k)!
			mut removed_absent := true
			for nb in after_rm.neighbors_view() {
				if nb.id == 4 {
					removed_absent = false
					break
				}
			}
			bool_sec = rm.removed && !pq.contains(4) && pq.len() == 3 && removed_absent
			after_rm.destroy()
			fres.destroy()
			allow.destroy()
			unsafe {
				samples.free()
				v0.free()
				v1.free()
			}
			pq.destroy()
		}
		'invalid_geometry' {
			bad_dim := int(ctx.when_int(case_id, 'int_input')!)
			bad_sub := int(ctx.when_int(case_id, 'int_arg')!)
			if mut q1 := quantize.new_quantized_index(drift_pq_cfg(bad_dim, bad_sub, 4, 65536,
				random.Seed{
					lo: 1
					hi: 2
				}))
			{
				q1.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			if mut q2 := quantize.new_quantized_index(drift_pq_cfg(4, 2, 257, 65536, random.Seed{
				lo: 1
				hi: 2
			}))
			{
				q2.destroy()
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
		}
		'dim_nan_bad_code' {
			mut q := quantize.new_quantized_index(drift_pq_cfg(4, 2, 2, 65536, random.Seed{
				lo: 1
				hi: 2
			}))!
			samples := [
				0.0,
				0.0,
				0.0,
				0.0,
				5.0,
				5.0,
				5.0,
				5.0,
			]
			v0 := [0.0, 0.0, 0.0, 0.0]
			bad_dim := [1.0, 2.0]
			nan_v := [math.nan(), 0.0, 0.0, 0.0]
			bad_codes := [u8(0), 2]
			mut codes_out := [u8(9), 9]
			mut recon := [7.0, 7.0, 7.0, 7.0]
			_ = q.train(&bg, samples)!
			q.add(1, v0)!

			if _ := q.encode_into(nan_v, mut codes_out) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			if _ := q.encode_into(bad_dim, mut codes_out) {
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			if _ := q.reconstruct_into(bad_codes, mut recon) {
			} else {
				int_sec = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			mut sentinel_untouched := codes_out[0] == 9 && codes_out[1] == 9
			for x in recon {
				if x != 7.0 {
					sentinel_untouched = false
					break
				}
			}
			bool_out = q.len() == 1 && sentinel_untouched
			unsafe {
				samples.free()
				v0.free()
				bad_dim.free()
				nan_v.free()
				bad_codes.free()
				codes_out.free()
				recon.free()
			}
			q.destroy()
		}
		'budget_and_dup_atomic' {
			// Codebook = 2*4*8 = 64 bytes; 1 entry = 2+16 = 18 bytes; budget 90 allows 1 vector, rejects 2nd.
			mut q := quantize.new_quantized_index(drift_pq_cfg(4, 2, 2, 90, random.Seed{
				lo: 1
				hi: 2
			}))!
			samples := [
				0.0,
				0.0,
				0.0,
				0.0,
				1.0,
				1.0,
				1.0,
				1.0,
			]
			v := [0.0, 0.0, 0.0, 0.0]
			_ = q.train(&bg, samples)!
			q.add(1, v)!
			if _ := q.add(1, v) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			if _ := q.add(2, v) {
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			bool_out = q.len() == 1
			unsafe {
				samples.free()
				v.free()
			}
			q.destroy()
		}
		'store_roundtrip_and_corrupt' {
			cfg := drift_pq_cfg(4, 2, 2, 65536, random.Seed{ lo: 7, hi: 9 })
			mut q := quantize.new_quantized_index(cfg)!
			samples := [
				0.0,
				0.0,
				0.0,
				0.0,
				5.0,
				5.0,
				5.0,
				5.0,
			]
			v0 := [0.0, 0.0, 0.0, 0.0]
			v1 := [5.0, 5.0, 5.0, 5.0]
			_ = q.train(&bg, samples)!
			q.add(1, v0)!
			q.add(2, v1)!
			mut st := make_pq_mem_store()!
			key := [u8(`p`), `q`, `k`]
			_ = q.save_to_store(&bg, mut st, key, .memory_only)!
			mut q2 := quantize.load_from_store(&bg, mut st, key, cfg)!
			mut c1 := [u8(0), 0]
			mut c2 := [u8(0), 0]
			mut codes_match := true
			for vid in [vector.VectorId(1), vector.VectorId(2)] {
				q.get_codes_into(vid, mut c1)!
				q2.get_codes_into(vid, mut c2)!
				if c1[0] != c2[0] || c1[1] != c2[1] {
					codes_match = false
				}
			}
			mut r1 := q.nearest(&bg, v0, 5)!
			mut r2 := q2.nearest(&bg, v0, 5)!
			mut neighbors_match := r1.len() == r2.len() && r1.len() == 2
			if neighbors_match {
				for i in 0 .. r1.len() {
					n1 := r1.at(i)!
					n2 := r2.at(i)!
					if n1.id != n2.id || math.abs(n1.distance - n2.distance) >= 1e-12 {
						neighbors_match = false
						break
					}
				}
			}
			bool_out = codes_match && neighbors_match
			unsafe {
				c1.free()
				c2.free()
			}
			r1.destroy()
			r2.destroy()
			q2.destroy()
			st.destroy()
			unsafe { key.free() }

			mut raw := q.encode_bytes()!
			raw[raw.len - 1] ^= u8(0xff)
			if mut bad := quantize.decode_bytes(raw, cfg) {
				bad.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			unsafe {
				raw.free()
				samples.free()
				v0.free()
				v1.free()
			}
			q.destroy()
		}
		'zero_and_canceled' {
			mut zq := quantize.QuantizedIndex{}
			v := [1.0, 0.0, 0.0, 0.0]
			if mut rz := zq.nearest(&bg, v, 1) {
				rz.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			mut q := quantize.new_quantized_index(drift_pq_cfg(4, 2, 2, 65536, random.Seed{
				lo: 1
				hi: 2
			}))!
			samples := [
				0.0,
				0.0,
				0.0,
				0.0,
				1.0,
				1.0,
				1.0,
				1.0,
			]
			mut bg_mut := bctx.background()
			mut cctx, mut cancel := bctx.with_cancel(mut bg_mut, bctx.ContextOptions{
				max_callbacks: 4
				max_children:  4
			})!
			cancel.cancel()
			if _ := q.train(&cctx, samples) {
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			cancel.close()
			cctx.destroy()
			q.destroy()
			unsafe {
				v.free()
				samples.free()
			}
		}
		'rabitq_train_and_rerank' {
			n_vecs := int(ctx.when_int(case_id, 'int_input')!)
			dim := int(ctx.when_int(case_id, 'int_arg')!)
			k := int(ctx.when_int(case_id, 'int_limit')!)
			cfg_rr := quantize.RabitqConfig{
				dim:                 dim
				metric:              .l2_squared
				fp_mode:             .approx
				normalize:           .raw
				zero_norm:           .reject
				tie_break:           .id_asc
				rerank:              .exact_rerank
				max_vectors:         n_vecs + 8
				max_containers:      16
				memory_budget_bytes: 4194304
				seed:                random.Seed{ lo: 67, hi: 68 }
				rng_algo:            .pcg32_v1
				checksum:            .crc32c
			}
			mut rb := quantize.new_rabitq_index(cfg_rr)!
			mut probe_v := []f64{len: dim, cap: dim, init: 1.0}
			if _ := rb.add(1, probe_v) {
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			mut rng := random.seeded(random.Seed{ lo: 71, hi: 72 }, .pcg32_v1)!
			mut centers := []f64{len: 6 * dim, cap: 6 * dim}
			mut data := []f64{len: n_vecs * dim, cap: n_vecs * dim}
			for i in 0 .. 6 * dim {
				centers[i] = rng.uniform_f64(-2.0, 2.0)!
			}
			for i in 0 .. n_vecs {
				c := i % 6
				for j in 0 .. dim {
					data[i * dim + j] = centers[c * dim + j] + rng.uniform_f64(-0.25, 0.25)!
				}
			}
			unsafe { centers.free() }
			_ = rb.train(&bg, data)!
			if mut bad := rb.nearest(&bg, probe_v, k, quantize.RabitqSearchOptions{
				rerank_k: k - 1
			})
			{
				bad.destroy()
			} else {
				int_sec = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			unsafe { probe_v.free() }
			mut flat := vector.new_flat_index(vector.FlatConfig{
				dim:                 dim
				metric:              .l2_squared
				fp_mode:             .approx
				normalize:           .raw
				zero_norm:           .reject
				tie_break:           .id_asc
				max_vectors:         n_vecs + 8
				max_containers:      16
				memory_budget_bytes: 4194304
				checksum:            .crc32c
			})!
			for i in 0 .. n_vecs {
				v := unsafe { data[i * dim..(i + 1) * dim] }
				flat.add(vector.VectorId(i + 1), v)!
				rb.add(vector.VectorId(i + 1), v)!
			}
			mut rec_sum := 0.0
			for qi in 0 .. 10 {
				qv := unsafe { data[qi * dim..(qi + 1) * dim] }
				mut rf := flat.nearest(&bg, qv, k)!
				mut rr := rb.nearest(&bg, qv, k, quantize.RabitqSearchOptions{ rerank_k: 40 })!
				rec_sum += vector.recall_at_k(rr.neighbors_view(), rf.neighbors_view(), k)!
				rf.destroy()
				rr.destroy()
			}
			bool_out = rec_sum / 10.0 >= 0.90
			mut allow := bitset.new_bitmap(bitset.BitmapConfig{ max_containers: 8 })!
			for id := 2; id <= 40; id += 2 {
				_ = allow.add(u32(id))!
			}
			q0 := unsafe { data[0..dim] }
			mut rfilt := rb.nearest_filtered(&bg, q0, 5, &allow, quantize.RabitqSearchOptions{
				rerank_k: 20
			})!
			mut all_ok := rfilt.len() == 5
			for nb in rfilt.neighbors_view() {
				if !allow.contains(u32(nb.id)) {
					all_ok = false
				}
			}
			rm := rb.remove(2)!
			bool_sec = all_ok && rm.removed && !rb.contains(2)
			rfilt.destroy()
			allow.destroy()
			flat.destroy()
			rb.destroy()
			unsafe { data.free() }
		}
		'rabitq_srbq_roundtrip_corrupt' {
			cfg := quantize.RabitqConfig{
				dim:                 16
				metric:              .l2_squared
				fp_mode:             .approx
				normalize:           .raw
				zero_norm:           .reject
				tie_break:           .id_asc
				rerank:              .exact_rerank
				max_vectors:         32
				max_containers:      8
				memory_budget_bytes: 262144
				seed:                random.Seed{ lo: 9, hi: 10 }
				rng_algo:            .pcg32_v1
				checksum:            .crc32c
			}
			mut rb := quantize.new_rabitq_index(cfg)!
			mut samples := []f64{len: 4 * 16, cap: 4 * 16}
			for i in 0 .. 4 * 16 {
				samples[i] = f64((i % 7) + 1) * 0.5
			}
			_ = rb.train(&bg, samples)!
			for i in 0 .. 4 {
				rb.add(vector.VectorId(i + 1), unsafe { samples[i * 16..(i + 1) * 16] })!
			}
			mut st := make_pq_mem_store()!
			key := [u8(`s`), `r`, `b`, `q`]
			_ = rb.save_to_store(&bg, mut st, key, .memory_only)!
			mut rb2 := quantize.load_rabitq_from_store(&bg, mut st, key, cfg)!
			q0 := unsafe { samples[0..16] }
			mut r1 := rb.nearest(&bg, q0, 3, quantize.RabitqSearchOptions{ rerank_k: 4 })!
			mut r2 := rb2.nearest(&bg, q0, 3, quantize.RabitqSearchOptions{ rerank_k: 4 })!
			mut eq := r1.len() == r2.len() && r1.len() == 3
			if eq {
				for i in 0 .. 3 {
					if r1.at(i)!.id != r2.at(i)!.id
						|| math.f64_bits(r1.at(i)!.distance) != math.f64_bits(r2.at(i)!.distance) {
						eq = false
					}
				}
			}
			bool_out = eq
			r1.destroy()
			r2.destroy()
			rb2.destroy()
			st.destroy()
			unsafe { key.free() }

			mut raw := rb.encode_bytes()!
			bad_seed := quantize.RabitqConfig{
				...cfg
				seed: random.Seed{ lo: 99, hi: 100 }
			}
			if mut b1 := quantize.decode_rabitq_bytes(raw, bad_seed) {
				b1.destroy()
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			raw[raw.len - 1] ^= u8(0xff)
			if mut b2 := quantize.decode_rabitq_bytes(raw, cfg) {
				b2.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			unsafe {
				raw.free()
				samples.free()
			}
			rb.destroy()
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
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['bool_secondary'] = json2.Any(bool_sec)
	obs_map['text_output'] = json2.Any(text_out)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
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

fn test_search_quantize_contract() ! {
	cases := [
		'pq-untrained-add-and-nearest-rejected',
		'pq-train-insufficient-samples-atomic',
		'pq-train-exact-centroids-and-reconstruct-into',
		'pq-adc-recall-against-flat-oracle',
		'pq-filtered-search-and-remove',
		'pq-dim-subspaces-indivisible-and-unset-rejected',
		'pq-dim-mismatch-nan-and-bad-code-atomic',
		'pq-memory-budget-and-duplicate-id-atomic',
		'pq-store-roundtrip-and-corrupt-rejected',
		'pq-zero-value-and-canceled-ctx-rejected',
		'quantize-rabitq-train-recall-and-exact-rerank',
		'quantize-rabitq-srbq-store-roundtrip-and-corrupt-rejected',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'search-quantize'
		test:     'tools.drift.tests.search_quantize_drift_test#test_search_quantize_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_quantize_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
