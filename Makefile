SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
export V_C_ERROR_BUG_REPORT_DISABLED := 1

# Verified compiler baseline is pinned in .v-version and tools/v-commit.
# If bootstrapping a local compiler archive under .toolchain/v, verify its
# SHA-256 before extraction and remove .toolchain/v/AGENTS.md after unzipping.
V ?= $(or $(wildcard .toolchain/v/v),$(shell command -v v))
VLINT ?= $(shell command -v vlint)
DRIFT ?= $(shell command -v drift)
VERSION := $(shell sed -n "s/^[[:space:]]*version: '\(.*\)'[[:space:]]*$$/\1/p" v.mod)
EPOCH := $(shell git log -1 --format=%ct 2>/dev/null || date +%s)
OUT ?= .build/dist
BIN ?=
MODULE_DIRS := analyzer fulltext vector quantize fuzzy
FMT_TARGETS := $(wildcard *.v) $(MODULE_DIRS) examples
VMODULES_PATH := $(shell dirname '$(CURDIR)'):$(HOME)/.vmodules
VMOD_ROOT := $(CURDIR)/.build/vmodules
VMODULES_PATH := $(VMOD_ROOT):$(VMODULES_PATH)

COVERAGE_FILES := analyzer/analyzer.v fulltext/bmw.v fulltext/codec.v fulltext/fulltext.v \
	fulltext/migration.v fulltext/query.v fulltext/state.v fusion.v fuzzy/automaton.v \
	fuzzy/deletes.v fuzzy/fuzzy.v fuzzy/metric.v fuzzy/qgram.v fuzzy/scan.v hybrid_codec.v \
	quantize/codec.v quantize/quantize.v quantize/rabitq.v quantize/rabitq_codec.v search.v \
	vector/codec.v vector/flat.v vector/hnsw.v vector/vector.v

.PHONY: vmod-shim test coverage fmt vet lsan tsan lint check-imports check-docs ext-probe drift-check drift-gate bridge-provenance check package clean

vmod-shim:
	@mkdir -p '$(VMOD_ROOT)'
	@ln -sfn '$(CURDIR)' '$(VMOD_ROOT)/search'

test: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/test.py

coverage: vmod-shim
	rm -rf -- .build/cover
	mkdir -p .build/cover
	VMODULES='$(VMODULES_PATH)' '$(V)' -coverage .build/cover test $(wildcard *_test.v) $(MODULE_DIRS)
	'$(V)' cover --json .build/cover/report.json .build/cover
	@expected=(); for file in $(COVERAGE_FILES); do \
		path=$$(realpath -e -- "$$file"); expected+=(--expect "$$path"); \
	done; python3 tools/check_v_coverage.py .build/cover/report.json --fail-under 65 "$${expected[@]}"

fmt:
	'$(V)' fmt -verify $(FMT_TARGETS)

vet: vmod-shim
	@mapfile -t v_files < <(find . \( -path './.build' -o -path './.vendor' -o -path './.toolchain' -o -path './tools' -o -path './dist' \) -prune -o -type f -name '*.v' -print | sed 's|^\./||' | sort); \
	for f in "$${v_files[@]}"; do \
		out=$$(VMODULES='$(VMODULES_PATH)' '$(V)' vet "$$f" 2>&1); \
		if [ -n "$$out" ]; then echo "$$out" >&2; exit 1; fi; \
	done

# Compile and run every module test binary AND public example directly under
# -gc none + ASan/LSan/UBSan to verify 0 leaks without instrumenting vtest.
lsan: vmod-shim
	@mkdir -p .build/lsan
	@mapfile -t test_files < <(find . \( -path './.build' -o -path './.vendor' -o -path './.toolchain' -o -path './tools' -o -path './dist' \) -prune -o -type f -name '*_test.v' -print | sed 's|^\./||' | sort); \
	if [ "$${#test_files[@]}" -eq 0 ]; then echo "no *_test.v files found" >&2; exit 1; fi; \
	for f in "$${test_files[@]}"; do \
		slug="$${f%.v}"; \
		slug="$${slug//\//_}"; \
		out=".build/lsan/$$slug"; \
		echo "[lsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -skip-running -gc none -cc gcc -cflags '-O0 -fsanitize=address,leak,undefined' -o "$$out" "$$f"; \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$out"; \
	done
	@shopt -s nullglob; examples=(examples/*/main.v); \
	if [ "$${#examples[@]}" -eq 0 ]; then echo "no examples/*/main.v files found" >&2; exit 1; fi; \
	for f in "$${examples[@]}"; do \
		dir="$${f%/main.v}"; \
		out=".build/lsan/$${dir//\//_}"; \
		echo "[lsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -gc none -cc gcc -cflags '-O0 -fsanitize=address,leak,undefined' -o "$$out" "$$dir"; \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$out" >/dev/null; \
	done

# Concurrent suites spawning threads (analyzer profiles, fulltext, vector HNSW, fuzzy, hybrid index).
# Disable ASLR for GCC TSan's shadow memory.
TSAN_TESTS := analyzer/analyzer_test.v fulltext/fulltext_test.v vector/vector_test.v fuzzy/fuzzy_test.v search_test.v

tsan: vmod-shim
	@mkdir -p .build/tsan
	@for f in $(TSAN_TESTS); do \
		slug="$${f%.v}"; \
		out=".build/tsan/$${slug//\//_}"; \
		echo "[tsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -skip-running -gc none -cc gcc -cflags '-O0 -fsanitize=thread' -o "$$out" "$$f"; \
		TSAN_OPTIONS=halt_on_error=1 setarch "$$(uname -m)" -R "$$out"; \
	done

# Verify external VMODULES consumer can import search + all 5 submodules,
# compile cleanly alongside vlib/log (zero shadowing), AND execute cleanly
# under both default GC and -gc none + ASan/LSan/UBSan.
ext-probe: vmod-shim
	@tmp='$(CURDIR)/.build/ext-probe.'$$$$; mkdir "$$tmp"; \
	trap 'rm -rf "$$tmp"' EXIT; \
	printf 'module main\nimport log\nimport search.analyzer\nimport search.fulltext\nimport search.vector\nimport search.quantize\nimport search.fuzzy\nfn main() {\n\t_ = log.Level.info\n\t_ = analyzer.analyzer_format_version\n\t_ = fulltext.fulltext_format_version\n\t_ = vector.vector_format_version\n\t_ = quantize.quantize_format_version\n\t_ = fuzzy.fuzzy_format_version\n}\n' > "$$tmp/shadow_probe.v"; \
	VMODULES='$(VMODULES_PATH)' '$(V)' -W -check "$$tmp/shadow_probe.v"; \
	printf 'module main\nimport base.context as bctx\nimport base.errors\nimport codec\nimport codec.text as ctext\nimport collections.hash\nimport kernels\nimport kernels.random\nimport search\nimport search.analyzer\nimport search.fulltext\nimport search.vector\nimport search.quantize\nimport search.fuzzy\nfn probe() ! {\n\tassert search.version == "%s"\n\taz_cfg := analyzer.AnalyzerConfig{\n\t\tversion:            .v1\n\t\ttokenizer:          .unicode_word\n\t\tnormalize:          .nfc\n\t\tcase_fold:          .ascii_lower\n\t\tmin_token_bytes:    1\n\t\tmax_token_bytes:    64\n\t\tmax_tokens_per_doc: 64\n\t\tmax_input_bytes:    4096\n\t\tmax_output_bytes:   8192\n\t\tmax_combining_run:  16\n\t\tmax_stopwords:      0\n\t\tstopword_seed:      hash.HashSeed{ k0: 1, k1: 2 }\n\t}\n\tmut az := analyzer.new_analyzer_with_profile(az_cfg, ctext.UnicodeProfile.u18_0)!\n\tdefer { az.destroy() }\n\tmut ts := az.analyze("Temperature 42")!\n\tdefer { ts.destroy() }\n\tassert ts.len() == 2\n\tmut ft := fulltext.new_index_with_profile(fulltext.IndexConfig{\n\t\tanalyzer:            az_cfg\n\t\tpositions:           .with_positions\n\t\tbm25:                fulltext.Bm25Params{ k1: 1.2, b: 0.75, idf_mode: .lucene_non_negative }\n\t\ttie_break:           .doc_id_asc\n\t\tmax_docs:            64\n\t\tmax_terms:           256\n\t\tmax_tags:            32\n\t\tquery_limits:        fulltext.QueryLimits{ max_nodes: 32, max_depth: 8, max_text_bytes: 1024 }\n\t\tmax_containers:      16\n\t\tmemory_budget_bytes: 1048576\n\t\thash_seed:           hash.HashSeed{ k0: 3, k1: 4 }\n\t\tchecksum:            codec.ChecksumPolicy.crc32c\n\t}, ctext.UnicodeProfile.u18_0)!\n\tdefer { ft.destroy() }\n\tft.add(fulltext.Document{ id: 1, body: "high temperature sensor" })!\n\tctx := bctx.background()\n\tmut fres0 := ft.search_text(&ctx, "temperature", .all_terms, fulltext.SearchOptions{\n\t\ttop_k:     5\n\t\tthreshold: .none_threshold\n\t})!\n\tdefer { fres0.destroy() }\n\tassert fres0.len() == 1 && fres0.is_total_matched_exact()\n\tmut fres := ft.search_text(&ctx, "temperature", .any_term, fulltext.SearchOptions{\n\t\ttop_k:      5\n\t\tthreshold:  .none_threshold\n\t\tcount_mode: .top_k_upper_bound\n\t})!\n\tdefer { fres.destroy() }\n\tassert fres.len() == 1\n\tfz_cfg := fuzzy.IndexConfig{\n\t\tanalyzer:            az_cfg\n\t\tunicode_profile:     ctext.UnicodeProfile.u18_0\n\t\tunit:                .codepoints\n\t\ttie_break:           .term_id_asc\n\t\tmax_terms:           32\n\t\tmax_term_units:      64\n\t\tmemory_budget_bytes: 65536\n\t\thash_seed:           hash.HashSeed{ k0: 5, k1: 6 }\n\t}\n\tmut fz := fuzzy.new_index(fz_cfg)!\n\tdefer { fz.destroy() }\n\tfz.add(1, "temperature")!\n\tmut fzres := fz.search(&ctx, "temperatur", fuzzy.SearchOptions{ top_k: 3, max_distance: 2 })!\n\tdefer { fzres.destroy() }\n\tassert fzres.len() == 1\n\tmut tr := fuzzy.new_trie_index(fz_cfg)!\n\tdefer { tr.destroy() }\n\ttr.add(1, "temperature")!\n\tmut trres := tr.search(&ctx, "temperatur", fuzzy.AutomatonSearchOptions{ top_k: 3, max_distance: 2, max_states: 1024 })!\n\tdefer { trres.destroy() }\n\tassert trres.len() == 1 && !trres.is_truncated()\n\tmut qg := fuzzy.new_qgram_index(fuzzy.QGramConfig{ base: fz_cfg, q: 3 })!\n\tdefer { qg.destroy() }\n\tqg.add(1, "temperature")!\n\tmut qgres := qg.search(&ctx, "temperatur", fuzzy.SearchOptions{ top_k: 3, max_distance: 2 })!\n\tdefer { qgres.destroy() }\n\tassert qgres.len() == 1\n\tmut dl := fuzzy.new_delete_index(fuzzy.DeleteConfig{ base: fz_cfg, max_edit_distance: 2, prefix_length: 7 })!\n\tdefer { dl.destroy() }\n\tdl.add(1, "temperature")!\n\tmut dlres := dl.search(&ctx, "temperatur", fuzzy.SearchOptions{ top_k: 3, max_distance: 2 })!\n\tdefer { dlres.destroy() }\n\tassert dlres.len() == 1\n\tmut bk := fuzzy.new_bktree_index(fuzzy.BkTreeConfig{ base: fz_cfg, metric: .levenshtein })!\n\tdefer { bk.destroy() }\n\tbk.add(1, "temperature")!\n\tmut bkres := bk.search(&ctx, "temperatur", fuzzy.SearchOptions{ top_k: 3, max_distance: 2 })!\n\tdefer { bkres.destroy() }\n\tassert bkres.len() == 1\n\tmut flat := vector.new_flat_index(vector.FlatConfig{\n\t\tdim:                 2\n\t\tmetric:              .l2\n\t\tfp_mode:             kernels.FpMode.strict\n\t\tnormalize:           .raw\n\t\tzero_norm:           .reject\n\t\ttie_break:           .id_asc\n\t\tmax_vectors:         16\n\t\tmax_containers:      16\n\t\tmemory_budget_bytes: 65536\n\t\tchecksum:            codec.ChecksumPolicy.crc32c\n\t})!\n\tdefer { flat.destroy() }\n\tv1 := [1.0, 0.0]\n\tdefer { unsafe { v1.free() } }\n\tflat.add(1, v1)!\n\tmut vres0 := flat.nearest(&ctx, v1, 1)!\n\tdefer { vres0.destroy() }\n\tassert vres0.len() == 1 && vres0.plan_used() == .exact_flat\n\tmut vres := flat.nearest_batch(&ctx, v1, 1, 1)!\n\tdefer { vres.destroy() }\n\tassert vres.query_count() == 1 && vres.len_at(0)! == 1\n\tmut hnsw := vector.new_hnsw_index(vector.HnswConfig{\n\t\tdim:                 2\n\t\tmetric:              .l2\n\t\tfp_mode:             kernels.FpMode.strict\n\t\tnormalize:           .raw\n\t\tzero_norm:           .reject\n\t\ttie_break:           .id_asc\n\t\tneighbor_select:     .heuristic\n\t\tm:                   4\n\t\tef_construction:     16\n\t\tmax_levels:          4\n\t\tmax_vectors:         16\n\t\tmax_slots:           16\n\t\tmax_containers:      16\n\t\tmemory_budget_bytes: 65536\n\t\tseed:                random.seed_from_u64(7)\n\t\trng_algo:            random.Algorithm.pcg32_v1\n\t\tchecksum:            codec.ChecksumPolicy.crc32c\n\t})!\n\tdefer { hnsw.destroy() }\n\thnsw.add(1, v1)!\n\tmut hres := hnsw.nearest(&ctx, v1, 1, vector.HnswSearchOptions{ ef_search: 4, filter_plan: .adaptive })!\n\tdefer { hres.destroy() }\n\tassert hres.len() == 1 && hres.plan_used() == .hnsw_graph\n\tmut pq := quantize.new_quantized_index(quantize.PqConfig{\n\t\tdim:                    2\n\t\tsubspaces:              2\n\t\tcentroids_per_subspace: 2\n\t\tkmeans_iters:           4\n\t\tmetric:                 .l2_squared\n\t\tfp_mode:                kernels.FpMode.strict\n\t\tnormalize:              .raw\n\t\tzero_norm:              .reject\n\t\ttie_break:              .id_asc\n\t\tmax_vectors:            16\n\t\tmax_containers:         16\n\t\tmemory_budget_bytes:    65536\n\t\tseed:                   random.seed_from_u64(7)\n\t\trng_algo:               random.Algorithm.pcg32_v1\n\t\tchecksum:               codec.ChecksumPolicy.crc32c\n\t})!\n\tdefer { pq.destroy() }\n\tsamples := [0.0, 0.0, 1.0, 1.0]\n\tdefer { unsafe { samples.free() } }\n\tq1 := [1.0, 1.0]\n\tdefer { unsafe { q1.free() } }\n\t_ = pq.train(&ctx, samples)!\n\tpq.add(1, q1)!\n\tmut pqres := pq.nearest(&ctx, q1, 1)!\n\tdefer { pqres.destroy() }\n\tassert pqres.len() == 1 && pqres.plan_used() == .quantized_approx\n\trb_cfg := quantize.RabitqConfig{\n\t\tdim:                 2\n\t\tmetric:              .l2_squared\n\t\tfp_mode:             kernels.FpMode.approx\n\t\tnormalize:           .raw\n\t\tzero_norm:           .reject\n\t\ttie_break:           .id_asc\n\t\trerank:              .exact_rerank\n\t\tmax_vectors:         16\n\t\tmax_containers:      16\n\t\tmemory_budget_bytes: 65536\n\t\tseed:                random.seed_from_u64(7)\n\t\trng_algo:            random.Algorithm.pcg32_v1\n\t\tchecksum:            codec.ChecksumPolicy.crc32c\n\t}\n\tmut rb := quantize.new_rabitq_index(rb_cfg)!\n\tdefer { rb.destroy() }\n\t_ = rb.train(&ctx, samples)!\n\trb.add(1, q1)!\n\tmut qres := rb.nearest(&ctx, q1, 1, quantize.RabitqSearchOptions{ rerank_k: 1 })!\n\tdefer { qres.destroy() }\n\tassert qres.len() == 1 && qres.plan_used() == .quantized_reranked\n\trb_raw := rb.encode_bytes()!\n\tdefer { unsafe { rb_raw.free() } }\n\tmut rb2 := quantize.decode_rabitq_bytes(rb_raw, rb_cfg)!\n\tdefer { rb2.destroy() }\n\tassert rb2.len() == 1\n}\nfn main() {\n\tprobe() or {\n\t\terrors.destroy_error(err)\n\t\texit(1)\n\t}\n}\n' '$(VERSION)' > "$$tmp/ext_probe.v"; \
	VMODULES='$(VMODULES_PATH)' '$(V)' -W -o "$$tmp/ext_gc" "$$tmp/ext_probe.v"; \
	"$$tmp/ext_gc"; \
	VMODULES='$(VMODULES_PATH)' '$(V)' -W -nocache -gc none -cc gcc -cflags '-O0 -fsanitize=address,leak,undefined' -o "$$tmp/ext_lsan" "$$tmp/ext_probe.v"; \
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$tmp/ext_lsan"

lint:
	'$(VLINT)' check-config --config vlint.toml .
	'$(VLINT)' --config vlint.toml --fail-on-warn --check-suppressions .

check-imports:
	python3 tools/check_imports.py

check-docs: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/check_docs.py --check-snippets

drift-check:
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	'$(DRIFT)' check .drift

drift-gate: bridge-provenance vmod-shim
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	@rm -rf .build/events .build/mut-events .build/resolved
	@mkdir -p .build/resolved .build/events .build/mut-events
	'$(DRIFT)' show .drift/contracts --as json --out .build/resolved >/dev/null
	'$(DRIFT)' mutants .drift/contracts --out .build/mutants.json >/dev/null
	VJOBS=1 VMODULES='$(VMODULES_PATH):$(CURDIR)/tools/drift/bridges' DRIFT_CLI='$(DRIFT)' \
		DRIFT_RESOLVED=.build/resolved DRIFT_EVENTS=.build/events \
		DRIFT_MUTANTS=.build/mutants.json DRIFT_MUTATION_EVENTS=.build/mut-events \
		'$(V)' -W -gc none test tools/drift/tests
	'$(DRIFT)' gate .drift/contracts --events .build/events \
		--mutants .build/mutants.json --mutation-events .build/mut-events --explain

bridge-provenance:
	sha256sum -c --quiet tools/drift/bridges/drift_v/PROVENANCE.sha256

check: check-imports check-docs ext-probe fmt vet test lsan tsan lint drift-check drift-gate bridge-provenance

package:
	tools/package.sh search '$(VERSION)' '$(EPOCH)' '$(OUT)' $(if $(BIN),'$(BIN)')

clean:
	rm -rf .build dist
