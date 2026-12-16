module main

import base.context as bctx
import base.errors
import codec
import collections.hash
import drift_v
import math
import search.analyzer
import search.fulltext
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

fn drift_az_cfg(stopwords []string) analyzer.AnalyzerConfig {
	return analyzer.AnalyzerConfig{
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
		stopwords:          stopwords
		stopword_seed:      hash.HashSeed{ k0: 1, k1: 2 }
	}
}

fn drift_ft_cfg(pos fulltext.PositionsPolicy, tie fulltext.TieBreakPolicy, budget u64, stopwords []string) fulltext.IndexConfig {
	return fulltext.IndexConfig{
		analyzer:            drift_az_cfg(stopwords)
		positions:           pos
		bm25:                fulltext.Bm25Params{
			k1:       1.2
			b:        0.75
			idf_mode: .lucene_non_negative
		}
		tie_break:           tie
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

fn run_fulltext_case(mut ctx drift_v.DriftContext, case_id string) ! {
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
		'bm25_ranking_order' {
			term := ctx.when_str(case_id, 'text_arg')!
			mut idx := fulltext.new_index(drift_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{}))!
			idx.add(fulltext.Document{ id: 1, body: 'temperature temperature' })!
			idx.add(fulltext.Document{ id: 2, body: 'temperature a b c' })!
			idx.add(fulltext.Document{ id: 3, body: 'pressure valve' })!
			mut res := idx.search_text(&bg, term, .all_terms, fulltext.SearchOptions{
				top_k:     5
				threshold: .none_threshold
			})!
			int_out = i64(res.len())
			items_out = []json2.Any{cap: res.len()}
			for h in res.hits_view() {
				items_out << json2.Any('${h.doc_id}')
			}
			s0 := res.at(0)!.score
			s1 := res.at(1)!.score
			bool_out = math.abs(s0 - 0.6951314) < 1e-5 && math.abs(s1 - 0.3901916) < 1e-5
			f0 := fmt4(s0)
			f1 := fmt4(s1)
			text_out = '${f0},${f1}'
			unsafe {
				f0.free()
				f1.free()
			}
			res.destroy()
			idx.destroy()
		}
		'bm25_tie_break' {
			term := ctx.when_str(case_id, 'text_arg')!
			mut idx_asc := fulltext.new_index(drift_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{}))!
			mut idx_desc := fulltext.new_index(drift_ft_cfg(.with_positions, .doc_id_desc, 1048576, []string{}))!
			idx_asc.add(fulltext.Document{ id: 5, body: 'pressure valve' })!
			idx_asc.add(fulltext.Document{ id: 2, body: 'pressure gauge' })!
			idx_desc.add(fulltext.Document{ id: 5, body: 'pressure valve' })!
			idx_desc.add(fulltext.Document{ id: 2, body: 'pressure gauge' })!
			mut r_asc := idx_asc.search_text(&bg, term, .all_terms, fulltext.SearchOptions{
				top_k:     5
				threshold: .none_threshold
			})!
			mut r_desc := idx_desc.search_text(&bg, term, .all_terms, fulltext.SearchOptions{
				top_k:     5
				threshold: .none_threshold
			})!
			items_out = []json2.Any{cap: 2}
			for h in r_asc.hits_view() {
				items_out << json2.Any('${h.doc_id}')
			}
			text_out = '${r_desc.at(0)!.doc_id},${r_desc.at(1)!.doc_id}'
			bool_out = r_asc.at(0)!.doc_id == 2 && r_asc.at(1)!.doc_id == 5
				&& r_desc.at(0)!.doc_id == 5 && r_desc.at(1)!.doc_id == 2
			r_asc.destroy()
			r_desc.destroy()
			idx_asc.destroy()
			idx_desc.destroy()
		}
		'boolean_set_semantics' {
			mut idx := fulltext.new_index(drift_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{}))!
			idx.add(fulltext.Document{ id: 1, body: 'alpha beta' })!
			idx.add(fulltext.Document{ id: 2, body: 'alpha beta gamma delta' })!
			idx.add(fulltext.Document{ id: 3, body: 'delta x y' })!
			idx.add(fulltext.Document{ id: 4, body: 'alpha only' })!
			idx.add(fulltext.Document{ id: 5, body: 'beta only' })!
			lim := fulltext.QueryLimits{
				max_nodes:      32
				max_depth:      8
				max_text_bytes: 256
			}
			mut qa := fulltext.term_query('alpha', lim)!
			mut qb := fulltext.term_query('beta', lim)!
			mut qd := fulltext.term_query('delta', lim)!
			mut qg := fulltext.term_query('gamma', lim)!
			mut q_ab := qa.and_query(&qb, lim)!
			mut q_or := q_ab.or_query(&qd, lim)!
			mut q_not := q_or.not_query(&qg, lim)!
			mut res := idx.search(&bg, &q_not, fulltext.SearchOptions{
				top_k:     10
				threshold: .none_threshold
			})!
			int_out = i64(res.len())
			items_out = []json2.Any{cap: res.len()}
			for h in res.hits_view() {
				items_out << json2.Any('${h.doc_id}')
			}
			res.destroy()
			q_not.destroy()
			q_or.destroy()
			q_ab.destroy()
			qg.destroy()
			qd.destroy()
			qb.destroy()
			qa.destroy()
			idx.destroy()
		}
		'phrase_order_and_gap' {
			phrase := ctx.when_str(case_id, 'text_arg')!
			sws := ['the']
			mut idx := fulltext.new_index(drift_ft_cfg(.with_positions, .doc_id_asc, 1048576, sws))!
			idx.add(fulltext.Document{ id: 1, body: 'high pressure valve' })!
			idx.add(fulltext.Document{ id: 2, body: 'high the pressure valve' })!
			idx.add(fulltext.Document{ id: 3, body: 'pressure high valve' })!
			lim := fulltext.QueryLimits{
				max_nodes:      16
				max_depth:      4
				max_text_bytes: 128
			}
			mut qp := fulltext.phrase_query(phrase, lim)!
			mut res := idx.search(&bg, &qp, fulltext.SearchOptions{
				top_k:     5
				threshold: .none_threshold
			})!
			int_out = i64(res.len())
			items_out = []json2.Any{cap: res.len()}
			for h in res.hits_view() {
				items_out << json2.Any('${h.doc_id}')
			}
			res.destroy()
			qp.destroy()
			idx.destroy()
			unsafe { (&array(&sws)).free() }
		}
		'phrase_without_positions' {
			phrase := ctx.when_str(case_id, 'text_arg')!
			mut idx := fulltext.new_index(drift_ft_cfg(.term_freq_only, .doc_id_asc, 1048576, []string{}))!
			idx.add(fulltext.Document{ id: 1, body: 'high pressure valve' })!
			lim := fulltext.QueryLimits{
				max_nodes:      16
				max_depth:      4
				max_text_bytes: 128
			}
			mut qp := fulltext.phrase_query(phrase, lim)!
			if mut res := idx.search(&bg, &qp, fulltext.SearchOptions{
				top_k:     5
				threshold: .none_threshold
			}) {
				res.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			qp.destroy()
			idx.destroy()
		}
		'tag_bitmap_interop' {
			term := ctx.when_str(case_id, 'text_arg')!
			tag := ctx.when_str(case_id, 'text_extra')!
			mut idx := fulltext.new_index(drift_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{}))!
			idx.add(fulltext.Document{ id: 1, body: 'sensor alpha', tags: ['dev'] })!
			idx.add(fulltext.Document{ id: 2, body: 'sensor beta', tags: ['prod'] })!
			mut pbm := idx.posting_bitmap(term)!
			mut tbm := idx.tag_bitmap(tag)!
			mut inter := pbm.intersection(&tbm)!
			int_out = i64(pbm.cardinality())
			int_sec = i64(inter.cardinality())
			lim := fulltext.QueryLimits{
				max_nodes:      16
				max_depth:      4
				max_text_bytes: 128
			}
			mut qt := fulltext.term_query(term, lim)!
			mut qtg := fulltext.tag_query(tag, lim)!
			mut q_and := qt.and_query(&qtg, lim)!
			mut res := idx.search(&bg, &q_and, fulltext.SearchOptions{
				top_k:     5
				threshold: .none_threshold
			})!
			items_out = []json2.Any{cap: res.len()}
			for h in res.hits_view() {
				items_out << json2.Any('${h.doc_id}')
			}
			res.destroy()
			q_and.destroy()
			qtg.destroy()
			qt.destroy()
			inter.destroy()
			tbm.destroy()
			pbm.destroy()
			idx.destroy()
		}
		'dup_upsert_remove' {
			mut idx := fulltext.new_index(drift_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{}))!
			idx.add(fulltext.Document{ id: 1, body: 'alpha beta' })!
			idx.add(fulltext.Document{ id: 2, body: 'theta' })!
			rev_before := idx.revision()
			if _ := idx.add(fulltext.Document{ id: 1, body: 'gamma' }) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			mut bm_gamma := idx.posting_bitmap('gamma')!
			mut bm_alpha := idx.posting_bitmap('alpha')!
			bool_out = idx.doc_count() == 2 && idx.term_count() == 3
				&& idx.revision() == rev_before && bm_gamma.cardinality() == 0
				&& bm_alpha.cardinality() == 1
			bm_gamma.destroy()
			bm_alpha.destroy()
			idx.upsert(fulltext.Document{ id: 1, body: 'gamma' })!
			bool_sec = idx.doc_count() == 2 && idx.term_count() == 2
			rem := idx.remove(2)!
			if !rem.removed {
				idx.destroy()
				return error('expected remove(2) to return removed=true')
			}
			int_out = i64(idx.doc_count())
			idx.destroy()
		}
		'snapshot_isolation' {
			term := ctx.when_str(case_id, 'text_arg')!
			mut idx := fulltext.new_index(drift_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{}))!
			idx.add(fulltext.Document{ id: 1, body: 'alpha one' })!
			idx.add(fulltext.Document{ id: 2, body: 'alpha two' })!
			mut snap := idx.snapshot()!
			_ = idx.remove(1)!
			idx.upsert(fulltext.Document{ id: 2, body: 'beta two' })!
			mut r_live := idx.search_text(&bg, term, .all_terms, fulltext.SearchOptions{
				top_k:     5
				threshold: .none_threshold
			})!
			int_sec = i64(r_live.len())
			r_live.destroy()
			idx.close()!
			idx.destroy()

			mut r_snap := snap.search_text(&bg, term, .all_terms, fulltext.SearchOptions{
				top_k:     5
				threshold: .none_threshold
			})!
			int_out = i64(r_snap.len())
			items_out = []json2.Any{cap: r_snap.len()}
			for h in r_snap.hits_view() {
				items_out << json2.Any('${h.doc_id}')
			}
			bool_out = snap.doc_count() == 2 && r_snap.snapshot_rev() == snap.revision()
			r_snap.destroy()
			snap.destroy()
		}
		'store_roundtrip_and_analyzer_guard' {
			cfg := drift_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{})
			mut idx := fulltext.new_index(cfg)!
			idx.add(fulltext.Document{ id: 1, body: 'sensor one' })!
			idx.add(fulltext.Document{ id: 2, body: 'sensor two' })!
			mut st := make_mem_store()!
			key := [u8(`s`), `f`, `t`]
			_ = idx.save_to_store(&bg, mut st, key, .memory_only)!
			mut idx2 := fulltext.load_from_store(&bg, mut st, key, cfg)!
			mut r2 := idx2.search_text(&bg, 'sensor', .all_terms, fulltext.SearchOptions{
				top_k:     5
				threshold: .none_threshold
			})!
			bool_out = r2.len() == 2 && idx2.analyzer_fingerprint() == idx.analyzer_fingerprint()
			items_out = []json2.Any{cap: r2.len()}
			for h in r2.hits_view() {
				items_out << json2.Any('${h.doc_id}')
			}
			r2.destroy()
			idx2.destroy()

			sws := ['the']
			cfg_bad := drift_ft_cfg(.with_positions, .doc_id_asc, 1048576, sws)
			if mut bad_idx := fulltext.load_from_store(&bg, mut st, key, cfg_bad) {
				bad_idx.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			unsafe {
				(&array(&sws)).free()
				key.free()
			}
			st.close() or { errors.destroy_error(err) }
			st.destroy()
			idx.destroy()
		}
		'corrupt_payload' {
			cfg := drift_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{})
			mut idx := fulltext.new_index(cfg)!
			idx.add(fulltext.Document{ id: 1, body: 'alpha beta' })!
			mut raw := idx.encode_bytes()!
			raw[raw.len - 1] ^= u8(0xff)
			if mut bad := fulltext.decode_bytes(raw, cfg) {
				bad.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			unsafe { raw.free() }
			idx.destroy()
		}
		'budget_and_query_depth' {
			depth_lim := int(ctx.when_int(case_id, 'int_limit')!)
			mut idx := fulltext.new_index(drift_ft_cfg(.with_positions, .doc_id_asc, 128, []string{}))!
			idx.add(fulltext.Document{ id: 1, body: 'one' })!
			if _ := idx.add(fulltext.Document{ id: 2, body: 'two three four five six' }) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			bool_out = idx.doc_count() == 1
			lim := fulltext.QueryLimits{
				max_nodes:      16
				max_depth:      depth_lim
				max_text_bytes: 128
			}
			mut q1 := fulltext.term_query('a', lim)!
			mut q2 := fulltext.term_query('b', lim)!
			mut q3 := fulltext.term_query('c', lim)!
			mut q12 := q1.and_query(&q2, lim)!
			if mut q123 := q12.and_query(&q3, lim) {
				q123.destroy()
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			q12.destroy()
			q3.destroy()
			q2.destroy()
			q1.destroy()
			idx.destroy()
		}
		'zero_unset_canceled' {
			mut zidx := fulltext.Index{}
			if mut rz := zidx.search_text(&bg, 'x', .all_terms, fulltext.SearchOptions{
				top_k:     1
				threshold: .none_threshold
			}) {
				rz.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			if mut bidx := fulltext.new_index(fulltext.IndexConfig{}) {
				bidx.destroy()
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			mut idx := fulltext.new_index(drift_ft_cfg(.with_positions, .doc_id_asc, 65536, []string{}))!
			if _ := idx.add(fulltext.Document{ id: 0, body: 'zero' }) {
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
			if mut r_can := idx.search_text(&cctx, 'x', .all_terms, fulltext.SearchOptions{
				top_k:     1
				threshold: .none_threshold
			}) {
				r_can.destroy()
			} else {
				int_tert = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			cancel.close()
			cctx.destroy()
			idx.destroy()
		}
		'unicode_profile_sfts_and_guard' {
			mut cfg := drift_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{})
			cfg = fulltext.IndexConfig{
				...cfg
				analyzer: analyzer.AnalyzerConfig{
					...cfg.analyzer
					normalize: .nfkc
				}
			}
			mut idx16 := fulltext.new_index_with_profile(cfg, .u16_0)!
			idx16.add(fulltext.Document{ id: 1, body: 'ga\xea\x9f\xb1' })!
			raw16 := idx16.encode_bytes()!
			meta16 := fulltext.inspect_sfts_header(raw16)!
			mut idx18 := fulltext.new_index_with_profile(cfg, .u18_0)!
			idx18.add(fulltext.Document{ id: 1, body: 'ga\xea\x9f\xb1' })!
			raw18 := idx18.encode_bytes()!
			meta18 := fulltext.inspect_sfts_header(raw18)!
			mut dec18 := fulltext.decode_bytes_with_profile(raw18, cfg, .u18_0)!
			mut r18 := dec18.search_text_with_profile(&bg, 'gas', .all_terms, .u18_0,
				fulltext.SearchOptions{
					top_k:     5
					threshold: .none_threshold
				})!
			items_out = []json2.Any{cap: r18.len()}
			for h in r18.hits_view() {
				items_out << json2.Any('${h.doc_id}')
			}
			bool_out = meta16.format_version == fulltext.fulltext_format_version
				&& meta16.unicode_profile == .u16_0
				&& meta18.format_version == fulltext.fulltext_format_version_v2
				&& meta18.unicode_profile == .u18_0 && r18.len() == 1
			r18.destroy()

			// Query-time profile divergence on .u18_0 index fails closed with 110211.
			if mut badq := dec18.search_text_with_profile(&bg, 'gas', .all_terms, .u16_0,
				fulltext.SearchOptions{
					top_k:     5
					threshold: .none_threshold
				}) {
				badq.destroy()
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			// Opening SFTS v2 (.u18_0) blob with legacy .u16_0 fails closed with 110211.
			if mut bad16 := fulltext.decode_bytes(raw18, cfg) {
				bad16.destroy()
			} else {
				int_sec = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			// Opening legacy SFTS v1 (.u16_0) blob under .u18_0 fails closed with 110211.
			if mut bad18 := fulltext.decode_bytes_with_profile(raw16, cfg, .u18_0) {
				bad18.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			bool_sec = int_out == 110211 && int_sec == 110211
			unsafe {
				raw16.free()
				raw18.free()
			}
			dec18.destroy()
			idx18.destroy()
			idx16.destroy()
		}
		'shadow_migration_cutover' {
			max_cu := int(ctx.when_int(case_id, 'int_limit')!)
			mut cfg := drift_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{})
			cfg = fulltext.IndexConfig{
				...cfg
				analyzer: analyzer.AnalyzerConfig{
					...cfg.analyzer
					normalize: .nfkc
				}
			}
			// Quota failure check.
			if _ := fulltext.plan_shadow_migration(fulltext.ShadowMigrationConfig{
				source_analyzer:         cfg.analyzer
				source_profile:          .u16_0
				target_config:           cfg
				target_profile:          .u18_0
				watermark_seq:           10
				max_catchup_entries:     max_cu
				source_index_bytes:      4096
				available_storage_bytes: 512
			}) {
			} else {
				int_out = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			mig_cfg := fulltext.ShadowMigrationConfig{
				source_analyzer:         cfg.analyzer
				source_profile:          .u16_0
				target_config:           cfg
				target_profile:          .u18_0
				watermark_seq:           10
				max_catchup_entries:     max_cu
				source_index_bytes:      4096
				available_storage_bytes: 4194304
			}
			plan := fulltext.plan_shadow_migration(mig_cfg)!
			bool_out = !plan.sfts_contains_raw_documents && plan.requires_raw_document_source
				&& plan.requires_mutation_journal && plan.source_fingerprint != plan.target_fingerprint

			mut sb := fulltext.new_shadow_builder(mig_cfg)!
			sb.backfill_doc(fulltext.Document{ id: 1, body: 'ga\xea\x9f\xb1' })!
			sb.backfill_doc(fulltext.Document{ id: 2, body: 'stale doc' })!
			sb.begin_catchup()!
			sb.apply_journal_entry(fulltext.JournalEntry{
				seq: 11
				op:  .upsert
				doc: fulltext.Document{ id: 3, body: 'fresh doc' }
			})!
			sb.apply_journal_entry(fulltext.JournalEntry{
				seq: 12
				op:  .remove
				doc: fulltext.Document{ id: 2 }
			})!
			if mut bad_sw := sb.finalize_for_switch(13) {
				bad_sw.destroy()
			} else {
				int_sec = i64(errors.code_of(err))
				errors.destroy_error(err)
			}
			sb.apply_journal_entry(fulltext.JournalEntry{
				seq: 13
				op:  .upsert
				doc: fulltext.Document{ id: 4, body: 'quiesced doc' }
			})!
			mut target := sb.finalize_for_switch(13)!
			int_tert = i64(target.doc_count())
			bool_sec = sb.phase() == .switched && target.unicode_profile() == .u18_0
				&& !target.contains(2) && target.contains(4)
			mut rgas := target.search_text_with_profile(&bg, 'gas', .all_terms, .u18_0,
				fulltext.SearchOptions{
					top_k:     5
					threshold: .none_threshold
				})!
			items_out = []json2.Any{cap: rgas.len()}
			for h in rgas.hits_view() {
				items_out << json2.Any('${h.doc_id}')
			}
			rgas.destroy()
			target.destroy()
			sb.destroy()
		}
		'phrase_skip_intersection' {
			p1 := ctx.when_str(case_id, 'text_arg')!
			p2 := ctx.when_str(case_id, 'text_extra')!
			mut idx := fulltext.new_index(drift_ft_cfg(.with_positions, .doc_id_asc, 1048576, []string{}))!
			idx.add(fulltext.Document{
				id:   1
				body: 'alpha alpha alpha alpha omega alpha alpha alpha'
			})!
			idx.add(fulltext.Document{
				id:   2
				body: 'alpha alpha beta omega beta alpha alpha'
			})!
			idx.add(fulltext.Document{
				id:   3
				body: 'alpha alpha alpha alpha alpha omega'
			})!
			lim := fulltext.QueryLimits{
				max_nodes:      16
				max_depth:      4
				max_text_bytes: 128
			}
			mut q1 := fulltext.phrase_query(p1, lim)!
			mut q2 := fulltext.phrase_query(p2, lim)!
			mut r1 := idx.search(&bg, &q1, fulltext.SearchOptions{
				top_k:     5
				threshold: .none_threshold
			})!
			mut r2 := idx.search(&bg, &q2, fulltext.SearchOptions{
				top_k:     5
				threshold: .none_threshold
			})!
			int_out = i64(r1.len())
			int_sec = i64(r2.len())
			bool_out = r2.len() == 1 && r2.at(0)!.doc_id == 1
			items_out = []json2.Any{cap: r1.len()}
			for h in r1.hits_view() {
				items_out << json2.Any('${h.doc_id}')
			}
			r2.destroy()
			r1.destroy()
			q2.destroy()
			q1.destroy()
			idx.destroy()
		}
		'bmw_bit_exact_topk' {
			q := ctx.when_str(case_id, 'text_arg')!
			top_k := int(ctx.when_int(case_id, 'int_limit')!)
			mut cfg := drift_ft_cfg(.term_freq_only, .doc_id_asc, 8388608, []string{})
			cfg = fulltext.IndexConfig{
				...cfg
				max_docs:  512
				max_terms: 512
			}
			mut idx := fulltext.new_index(cfg)!
			for d := 1; d <= 320; d++ {
				body := if d == 150 || d == 290 {
					'alpha alpha alpha alpha beta beta beta gamma'
				} else if d % 3 == 0 {
					'alpha gamma delta epsilon zeta eta theta'
				} else if d % 2 == 0 {
					'beta delta epsilon zeta eta theta iota'
				} else {
					'alpha beta delta epsilon zeta eta theta iota kappa'
				}
				idx.add(fulltext.Document{ id: fulltext.DocId(d), body: body })!
			}
			mut r_ex := idx.search_text(&bg, q, .any_term, fulltext.SearchOptions{
				top_k:      top_k
				threshold:  .none_threshold
				count_mode: .exact_total
			})!
			mut r_bm := idx.search_text(&bg, q, .any_term, fulltext.SearchOptions{
				top_k:      top_k
				threshold:  .none_threshold
				count_mode: .top_k_upper_bound
			})!
			mut bit_eq := r_ex.len() == r_bm.len() && r_ex.len() == top_k
			if bit_eq {
				for i in 0 .. r_ex.len() {
					he := r_ex.at(i)!
					hb := r_bm.at(i)!
					if he.doc_id != hb.doc_id || he.matched_terms != hb.matched_terms
						|| math.f64_bits(he.score) != math.f64_bits(hb.score) {
						bit_eq = false
						break
					}
				}
			}
			int_out = i64(r_bm.len())
			bool_out = bit_eq && r_ex.is_total_matched_exact() && !r_bm.is_total_matched_exact()
			bool_sec = r_bm.total_matched() >= r_ex.total_matched()
				&& r_bm.docs_evaluated() < r_ex.docs_evaluated()
			items_out = []json2.Any{cap: 2}
			if r_bm.len() >= 2 {
				items_out << json2.Any('${r_bm.at(0)!.doc_id}')
				items_out << json2.Any('${r_bm.at(1)!.doc_id}')
			}
			r_bm.destroy()
			r_ex.destroy()
			idx.destroy()
		}
		'bmw_robertson_fallback' {
			q := ctx.when_str(case_id, 'text_arg')!
			top_k := int(ctx.when_int(case_id, 'int_limit')!)
			mut cfg := drift_ft_cfg(.term_freq_only, .doc_id_asc, 1048576, []string{})
			cfg = fulltext.IndexConfig{
				...cfg
				bm25: fulltext.Bm25Params{
					k1:       1.2
					b:        0.75
					idf_mode: .robertson_classic
				}
			}
			mut idx := fulltext.new_index(cfg)!
			for d := 1; d <= 20; d++ {
				body := if d <= 4 {
					'common r0'
				} else if d <= 16 {
					'common r1'
				} else {
					'unique'
				}
				idx.add(fulltext.Document{ id: fulltext.DocId(d), body: body })!
			}
			mut r_ex := idx.search_text(&bg, q, .any_term, fulltext.SearchOptions{
				top_k:      top_k
				threshold:  .none_threshold
				count_mode: .exact_total
			})!
			mut r_bm := idx.search_text(&bg, q, .any_term, fulltext.SearchOptions{
				top_k:      top_k
				threshold:  .none_threshold
				count_mode: .top_k_upper_bound
			})!
			mut eq := r_ex.len() == r_bm.len() && r_ex.len() == top_k
			if eq {
				for i in 0 .. r_ex.len() {
					if r_ex.at(i)!.doc_id != r_bm.at(i)!.doc_id
						|| math.f64_bits(r_ex.at(i)!.score) != math.f64_bits(r_bm.at(i)!.score) {
						eq = false
						break
					}
				}
			}
			int_out = i64(r_bm.len())
			bool_out = eq
			bool_sec = r_bm.is_total_matched_exact()
			r_bm.destroy()
			r_ex.destroy()
			idx.destroy()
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

fn test_search_fulltext_contract() ! {
	cases := [
		'fulltext-add-and-bm25-ranking-order',
		'fulltext-bm25-deterministic-tie-break',
		'fulltext-boolean-and-or-not-set-semantics',
		'fulltext-phrase-query-respects-order-and-stopword-gap',
		'fulltext-phrase-query-rejected-without-positions',
		'fulltext-tag-bitmap-filter-and-posting-interop',
		'fulltext-duplicate-add-atomic-and-upsert-remove-exact-stats',
		'fulltext-snapshot-isolated-from-mutations',
		'fulltext-codec-and-store-roundtrip-with-analyzer-guard',
		'fulltext-corrupt-payload-rejected',
		'fulltext-memory-budget-and-query-depth-atomic',
		'fulltext-zero-value-unset-and-canceled-ctx-rejected',
		'fulltext-unicode-profile-sfts-compat-and-mismatch',
		'fulltext-shadow-migration-plan-and-cutover',
		'fulltext-phrase-skip-intersection-parity',
		'fulltext-bmw-bit-exact-topk-and-upper-bound',
		'fulltext-bmw-robertson-negative-idf-safe-fallback',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'search-fulltext'
		test:     'tools.drift.tests.search_fulltext_drift_test#test_search_fulltext_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_fulltext_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
	unsafe { (&array(&cases)).free() }
}
