module vector

import base.context as bctx
import collections.bitset
import kernels.random
import math

fn brute_force_top_k(vecs []f64, ids []VectorId, dim int, query []f64, k int, m Metric, tie TieBreakPolicy) ![]Neighbor {
	n := ids.len
	mut all := []Neighbor{len: n, cap: n}
	defer {
		unsafe { all.free() }
	}
	for i in 0 .. n {
		base := i * dim
		d := m.distance(query, vecs[base..base + dim])!
		all[i] = Neighbor{
			id:       ids[i]
			distance: d
		}
	}
	sort_neighbors_asc(mut all, tie)
	out_n := if n < k { n } else { k }
	mut out := []Neighbor{len: out_n, cap: out_n}
	for i in 0 .. out_n {
		out[i] = all[i]
	}
	return out
}

fn gen_clustered_corpus(n int, dim int, clusters int, seed random.Seed) !([]f64, []VectorId) {
	mut rng := random.seeded(seed, .pcg32_v1)!
	mut centers := []f64{len: clusters * dim, cap: clusters * dim}
	defer {
		unsafe { centers.free() }
	}
	for i in 0 .. clusters * dim {
		centers[i] = rng.uniform_f64(-10.0, 10.0)!
	}
	mut vecs := []f64{len: n * dim, cap: n * dim}
	mut ids := []VectorId{len: n, cap: n}
	for i in 0 .. n {
		ids[i] = VectorId(i + 1)
		c := i % clusters
		cbase := c * dim
		vbase := i * dim
		for d in 0 .. dim {
			noise := rng.normal(0.0, 0.35) or {
				unsafe {
					vecs.free()
					ids.free()
				}
				return err
			}
			vecs[vbase + d] = centers[cbase + d] + noise
		}
	}
	return vecs, ids
}

fn test_law_metric_axioms_and_triangle_inequality() ! {
	m_l2 := Metric{
		kind:      .l2
		fp_mode:   .strict
		zero_norm: .reject
	}
	m_cos := Metric{
		kind:      .cosine
		fp_mode:   .strict
		zero_norm: .reject
	}
	mut rng := random.seeded(random.Seed{ lo: 101, hi: 202 }, .pcg32_v1)!
	mut x := []f64{len: 8, cap: 8}
	mut y := []f64{len: 8, cap: 8}
	mut z := []f64{len: 8, cap: 8}
	defer {
		unsafe {
			x.free()
			y.free()
			z.free()
		}
	}
	for _ in 0 .. 40 {
		for d in 0 .. 8 {
			x[d] = rng.uniform_f64(-5.0, 5.0)!
			y[d] = rng.uniform_f64(-5.0, 5.0)!
			z[d] = rng.uniform_f64(-5.0, 5.0)!
		}
		dxx := m_l2.distance(x, x)!
		dxy := m_l2.distance(x, y)!
		dyx := m_l2.distance(y, x)!
		dyz := m_l2.distance(y, z)!
		dxz := m_l2.distance(x, z)!
		assert dxx == 0.0
		assert dxy >= 0.0
		assert math.abs(dxy - dyx) <= 1e-12
		assert dxz <= dxy + dyz + 1e-11

		cxx := m_cos.distance(x, x)!
		cxy := m_cos.distance(x, y)!
		cyx := m_cos.distance(y, x)!
		assert cxx >= 0.0 && cxx <= 1e-12
		assert cxy >= 0.0 && cxy <= 2.0
		assert math.abs(cxy - cyx) <= 1e-12
	}
}

fn test_law_flat_index_matches_brute_force_oracle() ! {
	ctx := bctx.background()
	dim := 6
	n := 36
	vecs, ids := gen_clustered_corpus(n, dim, 4, random.Seed{ lo: 7, hi: 13 })!
	defer {
		unsafe {
			vecs.free()
			ids.free()
		}
	}
	metrics := [MetricKind.l2_squared, .l2, .cosine, .dot_product]
	ties := [TieBreakPolicy.id_asc, .id_desc]
	q := [1.0, -0.5, 0.25, 2.0, -1.5, 0.75]
	defer {
		unsafe {
			metrics.free()
			ties.free()
			q.free()
		}
	}
	for mk in metrics {
		for tb in ties {
			mut idx := new_flat_index(FlatConfig{
				dim:                 dim
				metric:              mk
				fp_mode:             .strict
				normalize:           .raw
				zero_norm:           .reject
				tie_break:           tb
				max_vectors:         64
				max_containers:      16
				memory_budget_bytes: 262144
				checksum:            .crc32c
			})!
			for i in 0 .. n {
				base := i * dim
				idx.add(ids[i], vecs[base..base + dim])!
			}
			m := Metric{
				kind:      mk
				fp_mode:   .strict
				zero_norm: .reject
			}
			oracle := brute_force_top_k(vecs, ids, dim, q, 7, m, tb)!
			mut res := idx.nearest(&ctx, q, 7)!
			assert res.len() == oracle.len
			for j in 0 .. oracle.len {
				got := res.at(j)!
				assert got.id == oracle[j].id
				assert math.abs(got.distance - oracle[j].distance) <= 1e-12
			}
			res.destroy()
			unsafe { oracle.free() }
			idx.destroy()
		}
	}
}

fn test_law_hnsw_recall_at_10_clustered_250() ! {
	ctx := bctx.background()
	n := 250
	dim := 8
	k := 10
	ef_search := 32
	vecs, ids := gen_clustered_corpus(n, dim, 10, random.Seed{ lo: 42, hi: 7 })!
	defer {
		unsafe {
			vecs.free()
			ids.free()
		}
	}

	mut flat := new_flat_index(FlatConfig{
		dim:                 dim
		metric:              .l2
		fp_mode:             .strict
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		max_vectors:         n
		max_containers:      16
		memory_budget_bytes: 1048576
		checksum:            .crc32c
	})!

	mut hnsw := new_hnsw_index(HnswConfig{
		dim:                 dim
		metric:              .l2
		fp_mode:             .strict
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		neighbor_select:     .heuristic
		m:                   12
		ef_construction:     64
		max_levels:          8
		max_vectors:         n
		max_slots:           n * 2
		max_containers:      16
		memory_budget_bytes: 2097152
		seed:                random.Seed{
			lo: u64(42)
			hi: u64(7)
		}
		rng_algo:            .pcg32_v1
		checksum:            .crc32c
	})!

	for i in 0 .. n {
		base := i * dim
		flat.add(ids[i], vecs[base..base + dim])!
		hnsw.add(ids[i], vecs[base..base + dim])!
	}

	mut qrng := random.seeded(random.Seed{ lo: 9001, hi: 17 }, .pcg32_v1)!
	mut q := []f64{len: dim, cap: dim}
	defer {
		unsafe { q.free() }
	}
	mut total_recall := 0.0
	num_queries := 5
	for qi in 0 .. num_queries {
		qbase := (qi * 47) * dim
		for d in 0 .. dim {
			q[d] = vecs[qbase + d] + qrng.normal(0.0, 0.25)!
		}
		mut exact := flat.nearest(&ctx, q, k)!
		mut approx := hnsw.nearest(&ctx, q, k, HnswSearchOptions{ ef_search: ef_search })!
		r := recall_at_k(approx.neighbors_view(), exact.neighbors_view(), k)!
		total_recall += r
		exact.destroy()
		approx.destroy()
	}
	mean_recall := total_recall / f64(num_queries)
	assert mean_recall >= 0.90, 'expected HNSW recall@10 >= 0.90, got ${mean_recall}'
	hnsw.destroy()
	flat.destroy()
}

fn run_filtered_check(ctx &bctx.Context, flat &FlatIndex, hnsw &HnswIndex, allow &bitset.Bitmap, q []f64) ! {
	mut ef := flat.nearest_filtered(ctx, q, 5, allow)!
	mut ah := hnsw.nearest_filtered(ctx, q, 5, allow, HnswSearchOptions{ ef_search: 24 })!
	for nb in ah.neighbors_view() {
		assert allow.contains(u32(nb.id))
	}
	f_rec := recall_at_k(ah.neighbors_view(), ef.neighbors_view(), 5)!
	assert f_rec >= 0.80
	ef.destroy()
	ah.destroy()
}

fn populate_even_bitmap(mut allow bitset.Bitmap, ids []VectorId) ! {
	for id in ids {
		if id % 2 == 0 {
			_ = allow.add(u32(id))!
		}
	}
}

fn test_law_hnsw_filtered_recall() ! {
	ctx := bctx.background()
	n := 80
	dim := 8
	vecs, ids := gen_clustered_corpus(n, dim, 5, random.Seed{ lo: 314, hi: 159 })!
	defer {
		unsafe {
			vecs.free()
			ids.free()
		}
	}

	mut flat := new_flat_index(FlatConfig{
		dim:                 dim
		metric:              .l2
		fp_mode:             .strict
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		max_vectors:         n * 2
		max_containers:      16
		memory_budget_bytes: 1048576
		checksum:            .crc32c
	})!
	defer {
		flat.destroy()
	}
	mut hnsw := new_hnsw_index(HnswConfig{
		dim:                 dim
		metric:              .l2
		fp_mode:             .strict
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		neighbor_select:     .heuristic
		m:                   12
		ef_construction:     48
		max_levels:          8
		max_vectors:         n
		max_slots:           n * 2
		max_containers:      16
		memory_budget_bytes: 1048576
		seed:                random.Seed{
			lo: u64(314)
			hi: u64(159)
		}
		rng_algo:            .pcg32_v1
		checksum:            .crc32c
	})!
	defer {
		hnsw.destroy()
	}

	for i in 0 .. n {
		base := i * dim
		flat.add(ids[i], vecs[base..base + dim])!
		hnsw.add(ids[i], vecs[base..base + dim])!
	}

	q := unsafe { vecs[0..dim] }
	mut allow := bitset.new_bitmap(bitset.BitmapConfig{
		max_containers: 8
	})!
	defer {
		allow.destroy()
	}
	populate_even_bitmap(mut allow, ids)!
	run_filtered_check(&ctx, &flat, &hnsw, &allow, q)!
}

fn test_law_hnsw_tombstone_compact_recall() ! {
	ctx := bctx.background()
	n := 80
	dim := 8
	vecs, ids := gen_clustered_corpus(n, dim, 5, random.Seed{ lo: 314, hi: 159 })!
	defer {
		unsafe {
			vecs.free()
			ids.free()
		}
	}

	mut flat := new_flat_index(FlatConfig{
		dim:                 dim
		metric:              .l2
		fp_mode:             .strict
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		max_vectors:         n * 2
		max_containers:      16
		memory_budget_bytes: 1048576
		checksum:            .crc32c
	})!
	mut hnsw := new_hnsw_index(HnswConfig{
		dim:                 dim
		metric:              .l2
		fp_mode:             .strict
		normalize:           .raw
		zero_norm:           .reject
		tie_break:           .id_asc
		neighbor_select:     .heuristic
		m:                   12
		ef_construction:     48
		max_levels:          8
		max_vectors:         n
		max_slots:           n * 2
		max_containers:      16
		memory_budget_bytes: 1048576
		seed:                random.Seed{
			lo: u64(314)
			hi: u64(159)
		}
		rng_algo:            .pcg32_v1
		checksum:            .crc32c
	})!

	for i in 0 .. n {
		base := i * dim
		flat.add(ids[i], vecs[base..base + dim])!
		hnsw.add(ids[i], vecs[base..base + dim])!
	}

	// Delete 25% (20 vectors)
	for i := 0; i < 20; i++ {
		_ = flat.remove(ids[i])!
		_ = hnsw.remove(ids[i])!
	}
	assert hnsw.tombstone_count() == 20

	// Re-add id=5
	readd := unsafe { vecs[4 * dim..5 * dim] }
	flat.add(5, readd)!
	hnsw.add(5, readd)!

	mut e1 := flat.nearest(&ctx, readd, 10)!
	mut a1 := hnsw.nearest(&ctx, readd, 10, HnswSearchOptions{ ef_search: 32 })!
	r1 := recall_at_k(a1.neighbors_view(), e1.neighbors_view(), 10)!
	assert r1 >= 0.90
	e1.destroy()
	a1.destroy()

	// Compact and re-verify recall
	reclaimed := hnsw.compact(&ctx)!
	assert reclaimed == 20
	assert hnsw.tombstone_count() == 0

	mut e2 := flat.nearest(&ctx, readd, 10)!
	mut a2 := hnsw.nearest(&ctx, readd, 10, HnswSearchOptions{ ef_search: 32 })!
	r2 := recall_at_k(a2.neighbors_view(), e2.neighbors_view(), 10)!
	assert r2 >= 0.90
	e2.destroy()
	a2.destroy()
	hnsw.destroy()
	flat.destroy()
}

fn test_law_flat_batch_and_adaptive_filtered_exact_oracle() ! {
	ctx := bctx.background()
	n := 120
	dim := 16
	mut rng := random.seeded(random.seed_from_u64(0xac6465), .pcg32_v1)!
	mut vecs := []f64{len: n * dim, cap: n * dim}
	mut queries := []f64{len: 12 * dim, cap: 12 * dim}
	defer {
		unsafe {
			vecs.free()
			queries.free()
		}
	}
	for i in 0 .. n * dim {
		vecs[i] = rng.uniform_f64(-3.0, 3.0)!
	}
	for i in 0 .. 12 * dim {
		queries[i] = rng.uniform_f64(-3.0, 3.0)!
	}
	mut flat := new_flat_index(FlatConfig{
		dim:                 dim
		metric:              .cosine
		fp_mode:             .approx
		normalize:           .l2_normalize
		zero_norm:           .max_distance
		tie_break:           .id_asc
		max_vectors:         n + 8
		max_containers:      16
		memory_budget_bytes: 1048576
		checksum:            .crc32c
	})!
	defer {
		flat.destroy()
	}
	mut zero_v := []f64{len: dim, cap: dim}
	defer {
		unsafe { zero_v.free() }
	}
	flat.add(1, zero_v)!
	for i := 1; i < n; i++ {
		flat.add(VectorId(i + 1), unsafe { vecs[i * dim..(i + 1) * dim] })!
	}
	for j in 0 .. dim {
		queries[j] = 0.0
	}
	mut br := flat.nearest_batch(&ctx, queries, 12, 8)!
	defer {
		br.destroy()
	}
	for qi in 0 .. 12 {
		qs := unsafe { queries[qi * dim..(qi + 1) * dim] }
		mut sr := flat.nearest(&ctx, qs, 8)!
		bv := br.neighbors_view_at(qi)!
		sv := sr.neighbors_view()
		assert bv.len == sv.len
		for r in 0 .. sv.len {
			assert bv[r].id == sv[r].id
			assert math.f64_bits(bv[r].distance) == math.f64_bits(sv[r].distance)
		}
		sr.destroy()
	}
}
