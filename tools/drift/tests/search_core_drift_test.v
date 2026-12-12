module main

import base.context as bctx
import base.errors
import codec
import collections.hash
import drift_v
import kernels
import kernels.random
import math
import search
import search.analyzer
import search.fulltext
import search.vector
import storage
import x.json2

fn make_core_store() !storage.Store {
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

fn core_ft_cfg(budget u64) fulltext.IndexConfig {
	return fulltext.IndexConfig{
		analyzer:            analyzer.AnalyzerConfig{
			version:            .v1
			tokenizer:          .unicode_word
			normalize:          .nfc
			case_fold:          .ascii_lower
			min_token_bytes:    1
			max_token_bytes:    64
			max_tokens_per_doc: 128
			max_input_bytes:    4096
			max_output_bytes:   8192
			max_combining_run:  16
			max_stopwords:      16
			stopword_seed:      hash.HashSeed{ k0: 1, k1: 2 }
		}
		positions:           .with_positions
		bm25:                fulltext.Bm25Params{
			k1:       1.2
			b:        0.75
			idf_mode: .lucene_non_negative
		}
		tie_break:           .doc_id_asc
		max_docs:            128
		max_terms:           512
		max_tags:            64
		query_limits:        fulltext.QueryLimits{
			max_nodes:      32
			max_depth:      8
			max_text_bytes: 1024
		}
		max_containers:      16
		memory_budget_bytes: budget
		hash_seed:           hash.HashSeed{ k0: 3, k1: 4 }
		checksum:            codec.ChecksumPolicy.crc32c
	}
}

fn core_hnsw_cfg(dim int, budget u64) vector.HnswConfig {
	return vector.HnswConfig{
		dim:                 dim
		metric:              .cosine
		fp_mode:             kernels.FpMode.strict
		normalize:           .l2_normalize
		zero_norm:           .reject
		tie_break:           .id_asc
		neighbor_select:     .heuristic
		m:                   6
		ef_construction:     24
		max_levels:          6
		max_vectors:         128
		max_slots:           256
		max_containers:      16
		memory_budget_bytes: budget
		seed:                random.seed_from_u64(42)
		rng_algo:            random.Algorithm.pcg32_v1
		checksum:            codec.ChecksumPolicy.crc32c
	}
}

fn core_rrf_cfg() search.FusionConfig {
	return search.FusionConfig{
		mode:           .rrf
		rrf_k:          60.0
		lexical_weight: 1.0
		vector_weight:  1.0
		score_norm:     .none_norm
		tie_break:      .id_asc
	}
}

fn fmt4(v f64) string {
	scaled := math.round(v * 10000.0)
	iv := int(scaled)
	whole := iv / 10000
	frac := iv % 10000
	fstr := '${frac:04d}'
	res := '${whole}.${fstr}'
	unsafe { fstr.free() }
	return res
}

fn run_core_case(mut ctx drift_v.DriftContext, case_id string) ! {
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
		'evaluate_at_k' {
			k := int(ctx.when_int(case_id, 'int_limit')!)
			ret := [u32(10), 20, 30, 40]
			rel := [u32(20), 50]
			rep := search.evaluate_at_k(ret, rel, k)!
			int_out = i64(rep.hit_count)
			bool_out = math.abs(rep.recall_at_k - 0.5) < 1e-12
				&& math.abs(rep.precision_at_k - 0.25) < 1e-12
			f0 := fmt4(rep.recall_at_k)
			f1 := fmt4(rep.precision_at_k)
			text_out = '${f0},${f1}'
			unsafe {
				f0.free()
				f1.free()
			}
			dup := [u32(10), 10, 30]
			if _ := search.evaluate_at_k(dup, rel, k) {
			} else {
				int_sec = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			unsafe {
				ret.free()
				rel.free()
				dup.free()
			}
		}
		'fuse_rrf' {
			lex := [
				fulltext.SearchHit{ doc_id: 1, score: 5.0 },
				fulltext.SearchHit{ doc_id: 2, score: 3.0 },
			]
			vec := [
				vector.Neighbor{ id: 2, distance: 0.1 },
				vector.Neighbor{ id: 3, distance: 0.9 },
			]
			lex_swap := [
				fulltext.SearchHit{ doc_id: 2, score: 5.0 },
				fulltext.SearchHit{ doc_id: 3, score: 3.0 },
			]
			vec_swap := [
				vector.Neighbor{ id: 1, distance: 0.1 },
				vector.Neighbor{ id: 2, distance: 0.9 },
			]
			cfg := core_rrf_cfg()
			mut r1 := search.fuse(lex, vec, 3, cfg)!
			mut r2 := search.fuse(lex_swap, vec_swap, 3, cfg)!
			items_out = []json2.Any{cap: r1.len()}
			for h in r1.hits_view() {
				items_out << json2.Any('${h.id}')
			}
			mut sym := r1.len() == r2.len()
			for i in 0 .. r1.len() {
				if r1.at(i)!.id != r2.at(i)!.id
					|| math.abs(r1.at(i)!.score - r2.at(i)!.score) >= 1e-12 {
					sym = false
				}
			}
			bool_out = sym

			// Tie-break check: equal RRF scores (doc 5 lex rank 1, doc 2 vec rank 1)
			tl := [
				fulltext.SearchHit{ doc_id: 5, score: 1.0 },
			]
			tv := [
				vector.Neighbor{ id: 2, distance: 0.5 },
			]
			mut r_asc := search.fuse(tl, tv, 2, cfg)!
			cfg_desc := search.FusionConfig{
				mode:           .rrf
				rrf_k:          60.0
				lexical_weight: 1.0
				vector_weight:  1.0
				score_norm:     .none_norm
				tie_break:      .id_desc
			}
			mut r_desc := search.fuse(tl, tv, 2, cfg_desc)!
			bool_sec = r_asc.at(0)!.id == 2 && r_asc.at(1)!.id == 5 && r_desc.at(0)!.id == 5
				&& r_desc.at(1)!.id == 2
			r_asc.destroy()
			r_desc.destroy()
			r1.destroy()
			r2.destroy()
			unsafe {
				lex.free()
				vec.free()
				lex_swap.free()
				vec_swap.free()
				tl.free()
				tv.free()
			}
		}
		'fuse_weighted_linear' {
			lex := [
				fulltext.SearchHit{ doc_id: 1, score: 10.0 },
				fulltext.SearchHit{ doc_id: 2, score: 5.0 },
			]
			vec := [
				vector.Neighbor{ id: 2, distance: 0.1 },
				vector.Neighbor{ id: 1, distance: 0.9 },
			]
			cfg_mm := search.FusionConfig{
				mode:           .weighted_linear
				rrf_k:          0.0
				lexical_weight: 0.7
				vector_weight:  0.3
				score_norm:     .min_max
				tie_break:      .id_asc
			}
			mut r_mm := search.fuse(lex, vec, 2, cfg_mm)!
			items_out = []json2.Any{cap: r_mm.len()}
			for h in r_mm.hits_view() {
				items_out << json2.Any('${h.id}')
			}
			bool_out = math.abs(r_mm.at(0)!.score - 0.7) < 1e-12
				&& math.abs(r_mm.at(1)!.score - 0.3) < 1e-12
			r_mm.destroy()

			cfg_none := search.FusionConfig{
				mode:           .weighted_linear
				rrf_k:          0.0
				lexical_weight: 0.5
				vector_weight:  2.0
				score_norm:     .none_norm
				tie_break:      .id_asc
			}
			mut r_none := search.fuse(lex, vec, 2, cfg_none)!
			// doc 1: 0.5*10 + 2.0*(-0.9) = 3.2; doc 2: 0.5*5 + 2.0*(-0.1) = 2.3
			bool_sec = r_none.at(0)!.id == 1 && math.abs(r_none.at(0)!.score - 3.2) < 1e-12
				&& r_none.at(1)!.id == 2 && math.abs(r_none.at(1)!.score - 2.3) < 1e-12
			r_none.destroy()
			unsafe {
				lex.free()
				vec.free()
			}
		}
		'fuse_invalid_inputs' {
			lex := [fulltext.SearchHit{ doc_id: 1, score: 1.0 }]
			vec := [vector.Neighbor{ id: 1, distance: 0.2 }]
			if mut r0 := search.fuse(lex, vec, 1, search.FusionConfig{}) {
				r0.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			dup_lex := [
				fulltext.SearchHit{ doc_id: 1, score: 1.0 },
				fulltext.SearchHit{ doc_id: 1, score: 2.0 },
			]
			if mut r1 := search.fuse(dup_lex, vec, 1, core_rrf_cfg()) {
				r1.destroy()
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			nan_lex := [fulltext.SearchHit{ doc_id: 1, score: math.nan() }]
			if mut r2 := search.fuse(nan_lex, vec, 1, core_rrf_cfg()) {
				r2.destroy()
			} else {
				int_sec = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			if mut r3 := search.fuse(lex, vec, 0, core_rrf_cfg()) {
				r3.destroy()
			} else {
				int_tert = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			unsafe {
				lex.free()
				vec.free()
				dup_lex.free()
				nan_lex.free()
			}
		}
		'hybrid_add_and_tag_filter' {
			q_text := ctx.when_str(case_id, 'text_arg')!
			tag_val := ctx.when_str(case_id, 'text_extra')!
			cfg := search.HybridConfig{
				fulltext:       core_ft_cfg(1048576)
				vector_backend: .hnsw_ann
				hnsw:           core_hnsw_cfg(2, 262144)
				fusion:         core_rrf_cfg()
			}
			mut h := search.new_hybrid_index(cfg)!
			t_prod := ['prod']
			t_dev := ['dev']
			v1 := [1.0, 0.0]
			v2 := [0.95, 0.05]
			v3 := [0.8, 0.2]
			v4 := [0.0, 1.0]
			h.add(search.HybridDocument{ id: 1, body: 'temperature temperature', tags: t_prod, embedding: v1 })!
			h.add(search.HybridDocument{ id: 2, body: 'temperature sensor', tags: t_dev, embedding: v2 })!
			h.add(search.HybridDocument{ id: 3, body: 'temperature valve', tags: t_prod, embedding: v3 })!
			h.add(search.HybridDocument{ id: 4, body: 'humidity gauge', tags: t_dev, embedding: v4 })!

			mut res := h.search(&bg, q_text, v1, search.HybridSearchOptions{
				top_k:              4
				lexical_candidates: 4
				vector_candidates:  4
				multi_term:         .all_terms
				hnsw_ef_search:     8
				tag_filter:         .exact_tag
				filter_tag:         tag_val
			})!
			int_out = i64(res.len())
			items_out = []json2.Any{cap: res.len()}
			for hit in res.hits_view() {
				items_out << json2.Any('${hit.id}')
			}
			bool_out = res.len() == 2 && res.at(0)!.id == 1 && res.at(1)!.id == 3
			res.destroy()
			h.destroy()
			unsafe {
				(&array(&t_prod)).free()
				(&array(&t_dev)).free()
				v1.free()
				v2.free()
				v3.free()
				v4.free()
			}
		}
		'hybrid_rollback_atomic' {
			cfg := search.HybridConfig{
				fulltext:       core_ft_cfg(1048576)
				vector_backend: .hnsw_ann
				hnsw:           core_hnsw_cfg(2, 280)
				fusion:         core_rrf_cfg()
			}
			mut h := search.new_hybrid_index(cfg)!
			t_prod := ['prod']
			t_dev := ['dev']
			v1 := [1.0, 0.0]
			v2 := [0.0, 1.0]
			v_bad := [1.0, 0.0, 0.0]
			h.add(search.HybridDocument{ id: 1, body: 'alpha sensor', tags: t_prod, embedding: v1 })!
			mut r0 := h.search(&bg, 'alpha', v1, search.HybridSearchOptions{
				top_k:              1
				lexical_candidates: 2
				vector_candidates:  2
				multi_term:         .all_terms
				hnsw_ef_search:     4
				tag_filter:         .exact_tag
				filter_tag:         'prod'
			})!
			score0 := r0.at(0)!.score
			r0.destroy()

			before_raw := h.encode_bytes()!
			before_stats := h.stats()

			if _ := h.add(search.HybridDocument{ id: 2, body: 'beta', tags: t_dev, embedding: v_bad }) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}

			if _ := h.upsert(search.HybridDocument{ id: 1, body: 'replaced', tags: t_dev, embedding: v2 }) {
			} else {
				int_sec = i64(errors.code_of(err))
				errors.destroy_error(err)
			}

			after_raw := h.encode_bytes()!
			after_stats := h.stats()
			mut bytes_eq := before_raw.len == after_raw.len
			if bytes_eq {
				for bi in 0 .. before_raw.len {
					if before_raw[bi] != after_raw[bi] {
						bytes_eq = false
						break
					}
				}
			}
			stats_eq := after_stats.revision == before_stats.revision
				&& after_stats.doc_count == before_stats.doc_count
				&& after_stats.vector_count == before_stats.vector_count
				&& after_stats.fulltext_memory_bytes == before_stats.fulltext_memory_bytes
				&& after_stats.vector_memory_bytes == before_stats.vector_memory_bytes
			unsafe {
				before_raw.free()
				after_raw.free()
			}

			int_out = i64(h.len())
			mut r1 := h.search(&bg, 'alpha', v1, search.HybridSearchOptions{
				top_k:              1
				lexical_candidates: 2
				vector_candidates:  2
				multi_term:         .all_terms
				hnsw_ef_search:     4
				tag_filter:         .exact_tag
				filter_tag:         'prod'
			})!
			bool_out = bytes_eq && stats_eq && r1.len() == 1
				&& math.abs(r1.at(0)!.score - score0) < 1e-12 && h.stats().revision == 2
			r1.destroy()
			mut r_vec := h.search(&bg, 'nonexistent_term', v1, search.HybridSearchOptions{
				top_k:              1
				lexical_candidates: 2
				vector_candidates:  2
				multi_term:         .all_terms
				hnsw_ef_search:     4
				tag_filter:         .exact_tag
				filter_tag:         'prod'
			})!
			bool_sec = r_vec.len() == 1 && r_vec.at(0)!.id == 1
			r_vec.destroy()
			h.destroy()
			unsafe {
				(&array(&t_prod)).free()
				(&array(&t_dev)).free()
				v1.free()
				v2.free()
				v_bad.free()
			}
		}
		'hybrid_upsert_remove' {
			cfg := search.HybridConfig{
				fulltext:       core_ft_cfg(1048576)
				vector_backend: .hnsw_ann
				hnsw:           core_hnsw_cfg(2, 262144)
				fusion:         search.FusionConfig{
					mode:           .weighted_linear
					rrf_k:          0.0
					lexical_weight: 0.1
					vector_weight:  1.0
					score_norm:     .min_max
					tie_break:      .id_asc
				}
			}
			mut h := search.new_hybrid_index(cfg)!
			v_far := [0.0, 1.0]
			v_mid := [0.8, 0.2]
			v_near := [1.0, 0.0]
			h.add(search.HybridDocument{ id: 1, body: 'shared_term', embedding: v_far })!
			h.add(search.HybridDocument{ id: 2, body: 'shared_term', embedding: v_mid })!
			mut r_before := h.search(&bg, 'shared_term', v_near, search.HybridSearchOptions{
				top_k:              2
				lexical_candidates: 2
				vector_candidates:  2
				multi_term:         .all_terms
				hnsw_ef_search:     4
				tag_filter:         .none_filter
			})!
			before_ok := r_before.len() == 2 && r_before.at(0)!.id == 2 && r_before.at(1)!.id == 1
			r_before.destroy()

			h.upsert(search.HybridDocument{ id: 1, body: 'new_beta', embedding: v_near })!
			mut r_after := h.search(&bg, 'shared_term', v_near, search.HybridSearchOptions{
				top_k:              2
				lexical_candidates: 2
				vector_candidates:  2
				multi_term:         .any_term
				hnsw_ef_search:     4
				tag_filter:         .none_filter
			})!
			after_ok := r_after.len() == 2 && r_after.at(0)!.id == 1 && r_after.at(1)!.id == 2
			r_after.destroy()

			rem := h.remove(2)!
			reclaimed := h.compact(&bg)!
			bool_sec = before_ok && after_ok && reclaimed == 2
			bool_out = h.contains(2)
			int_out = if rem.removed && h.contains(1) && reclaimed == 2 { i64(1) } else { i64(0) }
			h.destroy()
			unsafe {
				v_far.free()
				v_mid.free()
				v_near.free()
			}
		}
		'hybrid_store_save_load' {
			cfg := search.HybridConfig{
				fulltext:       core_ft_cfg(1048576)
				vector_backend: .hnsw_ann
				hnsw:           core_hnsw_cfg(2, 262144)
				fusion:         core_rrf_cfg()
			}
			mut h := search.new_hybrid_index(cfg)!
			v1 := [1.0, 0.0]
			v2 := [0.5, 0.5]
			h.add(search.HybridDocument{ id: 1, body: 'temperature high', embedding: v1 })!
			h.add(search.HybridDocument{ id: 2, body: 'temperature low', embedding: v2 })!
			mut st := make_core_store()!
			key := [u8(`s`), `h`, `y`, `b`]
			_ = h.save_to_store(&bg, mut st, key, .memory_only)!
			mut h2 := search.load_from_store(&bg, mut st, key, cfg)!
			mut r2 := h2.search(&bg, 'temperature', v1, search.HybridSearchOptions{
				top_k:              2
				lexical_candidates: 2
				vector_candidates:  2
				multi_term:         .all_terms
				hnsw_ef_search:     4
				tag_filter:         .none_filter
			})!
			items_out = []json2.Any{cap: r2.len()}
			for hit in r2.hits_view() {
				items_out << json2.Any('${hit.id}')
			}
			bool_out = r2.len() == 2 && h2.len() == 2
			r2.destroy()
			h2.destroy()

			mut raw := h.encode_bytes()!
			raw[raw.len - 1] ^= u8(0xff)
			if mut bad := search.decode_hybrid_bytes(raw, cfg) {
				bad.destroy()
			} else {
				int_sec = i64(errors.code_of(err))
				bool_sec = true
				errors.destroy_error(err)
			}
			unsafe {
				raw.free()
				key.free()
				v1.free()
				v2.free()
			}
			st.close() or { errors.destroy_error(err) }
			st.destroy()
			h.destroy()
		}
		'hybrid_close' {
			cfg := search.HybridConfig{
				fulltext:       core_ft_cfg(1048576)
				vector_backend: .hnsw_ann
				hnsw:           core_hnsw_cfg(2, 262144)
				fusion:         core_rrf_cfg()
			}
			mut h := search.new_hybrid_index(cfg)!
			mut c := h.clone_handle()!
			c.close()!
			c.close()!
			v1 := [1.0, 0.0]
			if _ := h.add(search.HybridDocument{ id: 1, body: 'x', embedding: v1 }) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			mut clone_closed := false
			if mut r_c := c.search(&bg, 'x', v1, search.HybridSearchOptions{
				top_k:              1
				lexical_candidates: 1
				vector_candidates:  1
				multi_term:         .all_terms
				hnsw_ef_search:     2
				tag_filter:         .none_filter
			}) {
				r_c.destroy()
			} else {
				clone_closed = errors.code_of(err) == search.err_closed
				errors.destroy_error(err)
			}
			c.destroy()
			c.destroy()
			h.destroy()
			h.destroy()
			bool_out = clone_closed
			unsafe { v1.free() }
		}
		'hybrid_zero_and_canceled' {
			mut z := search.HybridIndex{}
			v1 := [1.0, 0.0]
			if _ := z.add(search.HybridDocument{ id: 1, body: 'x', embedding: v1 }) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			cfg := search.HybridConfig{
				fulltext:       core_ft_cfg(1048576)
				vector_backend: .hnsw_ann
				hnsw:           core_hnsw_cfg(2, 262144)
				fusion:         core_rrf_cfg()
			}
			mut h := search.new_hybrid_index(cfg)!
			mut bg_mut := bctx.background()
			mut cctx, mut cancel := bctx.with_cancel(mut bg_mut, bctx.ContextOptions{
				max_callbacks: 4
				max_children:  4
			})!
			cancel.cancel()
			if mut r_can := h.search(&cctx, 'x', v1, search.HybridSearchOptions{
				top_k:              1
				lexical_candidates: 1
				vector_candidates:  1
				multi_term:         .all_terms
				hnsw_ef_search:     2
				tag_filter:         .none_filter
			}) {
				r_can.destroy()
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			cancel.close()
			cctx.destroy()
			h.destroy()
			unsafe { v1.free() }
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

fn test_search_core_contract() ! {
	cases := [
		'core-evaluate-at-k-exact-recall-precision',
		'core-fuse-rrf-rank-symmetry-and-tie-break',
		'core-fuse-weighted-linear-min-max-and-none-norm',
		'core-fuse-invalid-inputs-rejected',
		'core-hybrid-add-search-and-tag-filter',
		'core-hybrid-cross-index-add-rollback-atomic',
		'core-hybrid-upsert-and-remove-consistent',
		'core-hybrid-transactional-store-save-load',
		'core-hybrid-close-rejects-subsequent-ops',
		'core-hybrid-zero-value-and-canceled-ctx-rejected',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'search-core'
		test:     'tools.drift.tests.search_core_drift_test#test_search_core_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_core_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
	unsafe { (&array(&cases)).free() }
}
