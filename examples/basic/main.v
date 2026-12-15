module main

import base.context as bctx
import base.errors
import codec
import codec.text as ctext
import collections.hash
import kernels
import kernels.random
import search
import search.analyzer
import search.fulltext
import search.fuzzy
import search.quantize
import search.vector
import storage

fn run() ! {
	stopwords := ['the', 'of']
	defer {
		unsafe { (&array(&stopwords)).free() }
	}
	az_cfg := analyzer.AnalyzerConfig{
		version:            .v1
		tokenizer:          .unicode_word
		normalize:          .nfc
		case_fold:          .ascii_lower
		min_token_bytes:    1
		max_token_bytes:    64
		max_tokens_per_doc: 64
		max_input_bytes:    4096
		max_output_bytes:   8192
		max_combining_run:  16
		max_stopwords:      8
		stopwords:          stopwords
		stopword_seed:      hash.HashSeed{
			k0: 11
			k1: 22
		}
	}

	mut az := analyzer.new_analyzer(az_cfg)!
	defer {
		az.destroy()
	}
	mut ts := az.analyze('The Temperature of Boiler')!
	defer {
		ts.destroy()
	}
	assert ts.len() == 2

	ft_cfg := fulltext.IndexConfig{
		analyzer:            az_cfg
		positions:           .with_positions
		bm25:                fulltext.Bm25Params{
			k1:       1.2
			b:        0.75
			idf_mode: .lucene_non_negative
		}
		tie_break:           .doc_id_asc
		max_docs:            64
		max_terms:           256
		max_tags:            32
		query_limits:        fulltext.QueryLimits{
			max_nodes:      32
			max_depth:      8
			max_text_bytes: 1024
		}
		max_containers:      16
		memory_budget_bytes: 1048576
		hash_seed:           hash.HashSeed{
			k0: 3
			k1: 4
		}
		checksum:            codec.ChecksumPolicy.crc32c
	}

	hnsw_cfg := vector.HnswConfig{
		dim:                 4
		metric:              .cosine
		fp_mode:             kernels.FpMode.strict
		normalize:           .l2_normalize
		zero_norm:           .reject
		tie_break:           .id_asc
		neighbor_select:     .heuristic
		m:                   4
		ef_construction:     16
		max_levels:          6
		max_vectors:         64
		max_slots:           128
		max_containers:      16
		memory_budget_bytes: 262144
		seed:                random.seed_from_u64(42)
		rng_algo:            random.Algorithm.pcg32_v1
		checksum:            codec.ChecksumPolicy.crc32c
	}

	hyb_cfg := search.HybridConfig{
		fulltext:       ft_cfg
		vector_backend: .hnsw_ann
		hnsw:           hnsw_cfg
		fusion:         search.FusionConfig{
			mode:           .rrf
			rrf_k:          60.0
			lexical_weight: 1.0
			vector_weight:  1.0
			score_norm:     .none_norm
			tie_break:      .id_asc
		}
	}

	mut hyb := search.new_hybrid_index(hyb_cfg)!
	defer {
		hyb.destroy()
	}

	tags_prod := ['prod']
	defer {
		unsafe { (&array(&tags_prod)).free() }
	}
	tags_dev := ['dev']
	defer {
		unsafe { (&array(&tags_dev)).free() }
	}
	e1 := [0.95, 0.05, 0.0, 0.0]
	defer {
		unsafe { e1.free() }
	}
	e2 := [0.1, 0.9, 0.0, 0.0]
	defer {
		unsafe { e2.free() }
	}

	hyb.add(search.HybridDocument{
		id:        1
		body:      'high temperature boiler sensor'
		tags:      tags_prod
		embedding: e1
	})!
	hyb.add(search.HybridDocument{
		id:        2
		body:      'ambient humidity gauge'
		tags:      tags_dev
		embedding: e2
	})!

	ctx := bctx.background()
	qvec := [1.0, 0.0, 0.0, 0.0]
	defer {
		unsafe { qvec.free() }
	}
	mut hres := hyb.search(&ctx, 'temperature', qvec, search.HybridSearchOptions{
		top_k:              2
		lexical_candidates: 4
		vector_candidates:  4
		multi_term:         .all_terms
		hnsw_ef_search:     8
		tag_filter:         .exact_tag
		filter_tag:         'prod'
	})!
	defer {
		hres.destroy()
	}
	assert hres.len() == 1
	top := hres.at(0)!
	assert top.id == 1

	mut st := storage.open_memory(storage.StoreConfig{
		page_size:             4096
		max_pages:             64
		max_wal_record_bytes:  65536
		max_wal_bytes:         262144
		max_keys:              32
		max_versions_per_key:  8
		max_active_snapshots:  8
		max_active_txs:        8
		max_savepoints_per_tx: 4
		max_key_bytes:         64
		max_value_bytes:       65536
		max_scan_rows:         32
		durability:            .memory_only
		checksum:              .crc32c
		recovery:              .strict_fail
		conflict_policy:       .first_committer_wins
		zero_on_free:          true
	})!
	defer {
		st.destroy()
	}

	prefix := [u8(`i`), `d`, `x`]
	defer {
		unsafe { prefix.free() }
	}
	_ = hyb.save_to_store(&ctx, mut st, prefix, .memory_only)!
	mut reloaded := search.load_from_store(&ctx, mut st, prefix, hyb_cfg)!
	defer {
		reloaded.destroy()
	}
	assert reloaded.len() == 2

	mut pq := quantize.new_quantized_index(quantize.PqConfig{
		dim:                    4
		subspaces:              2
		centroids_per_subspace: 2
		kmeans_iters:           4
		metric:                 .l2_squared
		fp_mode:                kernels.FpMode.strict
		normalize:              .raw
		zero_norm:              .reject
		tie_break:              .id_asc
		max_vectors:            16
		max_containers:         16
		memory_budget_bytes:    65536
		seed:                   random.seed_from_u64(9)
		rng_algo:               random.Algorithm.pcg32_v1
		checksum:               codec.ChecksumPolicy.crc32c
	})!
	defer {
		pq.destroy()
	}
	samples := [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
	defer {
		unsafe { samples.free() }
	}
	q_vec := [1.0, 1.0, 1.0, 1.0]
	defer {
		unsafe { q_vec.free() }
	}
	_ = pq.train(&ctx, samples)!
	pq.add(1, q_vec)!
	mut qres := pq.nearest(&ctx, q_vec, 1)!
	defer {
		qres.destroy()
	}
	assert qres.len() == 1

	mut fz := fuzzy.new_index(fuzzy.IndexConfig{
		analyzer:            az_cfg
		unicode_profile:     ctext.UnicodeProfile.u18_0
		unit:                .codepoints
		tie_break:           .term_id_asc
		max_terms:           32
		max_term_units:      64
		memory_budget_bytes: 65536
		hash_seed:           hash.HashSeed{
			k0: 5
			k1: 6
		}
	})!
	defer {
		fz.destroy()
	}
	fz.add(1, 'temperature')!
	fz.add(2, 'pressure')!
	mut fzres := fz.search(&ctx, 'temperatur', fuzzy.SearchOptions{
		top_k:        2
		max_distance: 2
	})!
	defer {
		fzres.destroy()
	}
	assert fzres.len() == 1 && fzres.at(0)!.term_id == 1
	println('search example ok')
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('search example failed')
		exit(1)
	}
}
