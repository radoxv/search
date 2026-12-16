module fulltext

import base.context as bctx
import base.errors
import base.resources
import codec.text as ctext
import collections.bitset
import collections.hash
import search.analyzer
import sync
import sync.stdatomic

const bmw_block_size = 64
const fulltext_max_map_entries = 805306368

struct PostingEntry {
mut:
	doc_id    DocId
	tf        int
	doc_len   int
	positions []int
}

struct PostingBlock {
mut:
	max_doc_id DocId
	max_tf     int
	min_dl_num int
	min_dl_den int
}

struct TermEntry {
mut:
	text           []u8
	hash           u64
	next_bucket    int
	live           bool
	doc_bitmap     bitset.Bitmap
	container_keys []u16
	postings       []PostingEntry
	blocks         []PostingBlock
}

struct TagEntry {
mut:
	text           []u8
	hash           u64
	next_bucket    int
	live           bool
	doc_bitmap     bitset.Bitmap
	container_keys []u16
}

struct DocEntry {
mut:
	id       DocId
	live     bool
	doc_len  int
	term_ids []int
	tag_ids  []int
}

struct FullTextData {
mut:
	az                  analyzer.Analyzer
	ranker              Ranker
	positions           PositionsPolicy
	max_docs            int
	max_terms           int
	max_tags            int
	query_limits        QueryLimits
	max_containers      int
	memory_budget_bytes u64
	hash_seed           hash.HashSeed
	hb                  hash.HashBuilder
	budget              resources.Budget
	active_lease        resources.Lease
	has_active_lease    bool
	used_bytes          u64
	live_docs           bitset.Bitmap
	live_doc_keys       []u16
	docs                []DocEntry
	free_docs           []int
	doc_map             hash.HashMap[u64, int]
	terms               []TermEntry
	free_terms          []int
	term_buckets        hash.HashMap[u64, int]
	tags                []TagEntry
	free_tags           []int
	tag_buckets         hash.HashMap[u64, int]
	live_doc_count      int
	live_term_count     int
	live_tag_count      int
	total_tokens        u64
}

struct FullTextState {
mut:
	mtx          &sync.Mutex = unsafe { nil }
	refs         i64
	closed       bool
	index_id     u64
	rev          u64
	az_fp        u64
	owned_az_cfg analyzer.AnalyzerConfig
	data         FullTextData
}

struct FullTextIdCounter {
mut:
	next u64 = 1
}

const fulltext_id_counter = FullTextIdCounter{}

fn next_fulltext_index_id() u64 {
	ptr := unsafe { &u64(&fulltext_id_counter.next) }
	return u64(stdatomic.add_u64(ptr, 1))
}

fn next_pow2_at_least_4_u64(count int) int {
	cap_limit := u64(1073741824)
	n := if count <= 0 {
		u64(4)
	} else if u64(count) >= cap_limit / u64(2) {
		cap_limit
	} else {
		u64(count) * u64(2)
	}
	mut p := u64(4)
	for p < n && p < cap_limit {
		p *= 2
	}
	return int(p)
}

fn bytes_equal(a []u8, b []u8) bool {
	if a.len != b.len {
		return false
	}
	for i in 0 .. a.len {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

fn clone_bytes(src []u8) []u8 {
	if src.len == 0 {
		return []u8{}
	}
	mut out := []u8{len: src.len, cap: src.len}
	for i in 0 .. src.len {
		out[i] = src[i]
	}
	return out
}

fn clone_ints(src []int) []int {
	if src.len == 0 {
		return []int{}
	}
	mut out := []int{len: src.len, cap: src.len}
	for i in 0 .. src.len {
		out[i] = src[i]
	}
	return out
}

fn clone_string_owned(s string) string {
	if s == '' {
		return ''
	}
	return s.clone()
}

fn clone_analyzer_config(cfg analyzer.AnalyzerConfig) analyzer.AnalyzerConfig {
	loc := clone_string_owned(cfg.locale)
	mut sws := []string{}
	if cfg.stopwords.len > 0 {
		sws = []string{cap: cfg.stopwords.len}
		unsafe {
			sws.flags.set(.noslices)
		}
		for sw in cfg.stopwords {
			sws << clone_string_owned(sw)
		}
	}
	return analyzer.AnalyzerConfig{
		version:            cfg.version
		tokenizer:          cfg.tokenizer
		normalize:          cfg.normalize
		case_fold:          cfg.case_fold
		locale:             loc
		min_token_bytes:    cfg.min_token_bytes
		max_token_bytes:    cfg.max_token_bytes
		max_tokens_per_doc: cfg.max_tokens_per_doc
		max_input_bytes:    cfg.max_input_bytes
		max_output_bytes:   cfg.max_output_bytes
		max_combining_run:  cfg.max_combining_run
		max_stopwords:      cfg.max_stopwords
		stopwords:          sws
		stopword_seed:      cfg.stopword_seed
	}
}

fn free_analyzer_config(mut cfg analyzer.AnalyzerConfig) {
	unsafe {
		if cfg.locale.len > 0 {
			cfg.locale.free()
		}
		if cfg.stopwords.cap > 0 {
			cfg.stopwords.free()
		}
	}
	cfg = analyzer.AnalyzerConfig{}
}

fn check_ctx(ctx &bctx.Context) ! {
	if ctx == unsafe { nil } || !ctx.is_initialized() {
		return errors.new_literal(err_invalid_context, .invalid_input, 'invalid or uninitialized context')
	}
	ctx.check() or {
		code := errors.code_of(err)
		cat := errors.category_of(err)
		errors.destroy_error(err)
		if code == bctx.err_canceled || cat == .canceled {
			return errors.new_literal(err_canceled, .canceled, 'operation canceled by context')
		}
		if code == bctx.err_deadline_exceeded || cat == .timeout {
			return errors.new_literal(err_deadline_exceeded, .timeout, 'operation deadline exceeded')
		}
		return errors.new_literal(err_invalid_context, .invalid_input, 'invalid context state')
	}
}

fn map_analyzer_err(e IError) IError {
	code := errors.code_of(e)
	errors.destroy_error(e)
	if code == analyzer.err_invalid_utf8 {
		return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid UTF-8 in text')
	}
	if code == analyzer.err_limit_exceeded {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'analyzer limit exceeded')
	}
	return errors.new_literal(err_invalid_config, .invalid_input, 'analyzer error')
}

fn map_bitset_err(e IError) IError {
	code := errors.code_of(e)
	errors.destroy_error(e)
	if code == bitset.err_limit_exceeded {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fulltext max_containers exceeded')
	}
	return errors.new_literal(err_invalid_config, .invalid_input, 'bitset error')
}

fn contains_u16(keys []u16, key u16) bool {
	for k in keys {
		if k == key {
			return true
		}
	}
	return false
}

fn can_add_to_bitmap(bm &bitset.Bitmap, keys []u16, id u32, max_containers int) bool {
	key := u16(id >> 16)
	if contains_u16(keys, key) {
		return true
	}
	return bm.container_count() < max_containers
}

fn bitmap_add_tracked(mut bm bitset.Bitmap, mut keys []u16, id u32) ! {
	before := bm.container_count()
	_ = bm.add(id) or { return map_bitset_err(err) }
	if bm.container_count() > before {
		unsafe {
			keys.flags.set(.noslices)
		}
		keys << u16(id >> 16)
	}
}

fn bitmap_remove_tracked(mut bm bitset.Bitmap, mut keys []u16, id u32) {
	before := bm.container_count()
	if _ := bm.remove(id) {
	} else {
		errors.destroy_error(err)
		return
	}
	if bm.container_count() < before {
		key := u16(id >> 16)
		for i in 0 .. keys.len {
			if keys[i] == key {
				last := keys.len - 1
				if i != last {
					keys[i] = keys[last]
				}
				keys.pop()
				break
			}
		}
	}
}

fn doc_footprint_bytes(unique_terms int, pos_count int, unique_tags int) u64 {
	return u64(64) + u64(unique_terms) * u64(24) + u64(pos_count) * u64(8) + u64(unique_tags) * u64(16)
}

fn alloc_budget(limit_bytes u64) !resources.Budget {
	return resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(limit_bytes)
			hard: resources.finite_limit(limit_bytes)
		}
		max_active_leases: 64
	}) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'failed to initialize memory budget')
	}
}

fn sync_active_lease_locked(mut d FullTextData, new_used_bytes u64) ! {
	if new_used_bytes == 0 {
		if d.has_active_lease {
			d.active_lease.close()
			d.has_active_lease = false
		}
		d.used_bytes = 0
		return
	}
	if d.has_active_lease && d.active_lease.amount() == new_used_bytes {
		d.used_bytes = new_used_bytes
		return
	}
	if d.has_active_lease {
		d.active_lease.close()
		d.has_active_lease = false
	}
	lease := d.budget.acquire(new_used_bytes) or {
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fulltext memory_budget_bytes exceeded')
	}
	d.active_lease = lease
	d.has_active_lease = true
	d.used_bytes = new_used_bytes
}

fn clone_u16s(src []u16) []u16 {
	if src.len == 0 {
		return []u16{}
	}
	mut out := []u16{len: src.len, cap: src.len}
	for i in 0 .. src.len {
		out[i] = src[i]
	}
	return out
}

fn clone_bitmap_iter(mut it bitset.BitmapIter, mut out bitset.Bitmap) ! {
	for {
		id := it.next() or { break }
		_ = out.add(id) or { return map_bitset_err(err) }
	}
}

fn clone_bitmap(src &bitset.Bitmap, max_containers int) !bitset.Bitmap {
	mut out := bitset.new_bitmap(bitset.BitmapConfig{
		max_containers: max_containers
	}) or { return map_bitset_err(err) }
	mut it := src.iter()
	clone_bitmap_iter(mut it, mut out) or {
		out.destroy()
		return err
	}
	return out
}

fn validate_fulltext_profile(profile ctext.UnicodeProfile) ! {
	profile.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'unicode profile must not be unset')
	}
}

fn init_fulltext_data(cfg IndexConfig, az_cfg analyzer.AnalyzerConfig, profile ctext.UnicodeProfile) !FullTextData {
	validate_fulltext_profile(profile)!
	mut az := analyzer.new_analyzer_with_profile(az_cfg, profile) or {
		return map_analyzer_err(err)
	}
	mut ok := false
	defer {
		if !ok {
			az.destroy()
		}
	}
	ranker := new_ranker(cfg.bm25, cfg.tie_break)!
	mut live_docs := bitset.new_bitmap(bitset.BitmapConfig{
		max_containers: cfg.max_containers
	}) or { return map_bitset_err(err) }
	defer {
		if !ok {
			live_docs.destroy()
		}
	}
	doc_pow2 := next_pow2_at_least_4_u64(cfg.max_docs)
	doc_init := if doc_pow2 < 16 { doc_pow2 } else { 16 }
	mut doc_map := hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  doc_init
		max_cap:      doc_pow2
		max_load_num: 3
		max_load_den: 4
		seed:         cfg.hash_seed
	}, hash.hash_u64_key, hash.eq_u64)!
	defer {
		if !ok {
			doc_map.destroy()
		}
	}
	term_pow2 := next_pow2_at_least_4_u64(cfg.max_terms)
	term_init := if term_pow2 < 16 { term_pow2 } else { 16 }
	mut term_buckets := hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  term_init
		max_cap:      term_pow2
		max_load_num: 3
		max_load_den: 4
		seed:         cfg.hash_seed
	}, hash.hash_u64_key, hash.eq_u64)!
	defer {
		if !ok {
			term_buckets.destroy()
		}
	}
	tag_pow2 := next_pow2_at_least_4_u64(cfg.max_tags)
	tag_init := if tag_pow2 < 16 { tag_pow2 } else { 16 }
	mut tag_buckets := hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  tag_init
		max_cap:      tag_pow2
		max_load_num: 3
		max_load_den: 4
		seed:         cfg.hash_seed
	}, hash.hash_u64_key, hash.eq_u64)!
	defer {
		if !ok {
			tag_buckets.destroy()
		}
	}
	mut budget := alloc_budget(cfg.memory_budget_bytes)!
	ok = true
	return FullTextData{
		az:                  az
		ranker:              ranker
		positions:           cfg.positions
		max_docs:            cfg.max_docs
		max_terms:           cfg.max_terms
		max_tags:            cfg.max_tags
		query_limits:        cfg.query_limits
		max_containers:      cfg.max_containers
		memory_budget_bytes: cfg.memory_budget_bytes
		hash_seed:           cfg.hash_seed
		hb:                  hash.new_hash_builder(cfg.hash_seed)
		budget:              budget
		live_docs:           live_docs
		live_doc_keys:       []u16{}
		docs:                []DocEntry{}
		free_docs:           []int{}
		doc_map:             doc_map
		terms:               []TermEntry{}
		free_terms:          []int{}
		term_buckets:        term_buckets
		tags:                []TagEntry{}
		free_tags:           []int{}
		tag_buckets:         tag_buckets
	}
}

fn free_fulltext_data(mut d FullTextData) {
	if d.has_active_lease {
		d.active_lease.close()
		d.has_active_lease = false
	}
	d.used_bytes = 0
	for mut doc in d.docs {
		unsafe {
			if doc.term_ids.cap > 0 {
				doc.term_ids.free()
			}
			if doc.tag_ids.cap > 0 {
				doc.tag_ids.free()
			}
		}
	}
	for mut t in d.terms {
		if t.live {
			t.doc_bitmap.destroy()
			for mut pe in t.postings {
				unsafe {
					if pe.positions.cap > 0 {
						pe.positions.free()
					}
				}
			}
			unsafe {
				if t.postings.cap > 0 {
					t.postings.free()
				}
				if t.blocks.cap > 0 {
					t.blocks.free()
				}
				if t.text.cap > 0 {
					t.text.free()
				}
				if t.container_keys.cap > 0 {
					t.container_keys.free()
				}
			}
		}
	}
	for mut tg in d.tags {
		if tg.live {
			tg.doc_bitmap.destroy()
			unsafe {
				if tg.text.cap > 0 {
					tg.text.free()
				}
				if tg.container_keys.cap > 0 {
					tg.container_keys.free()
				}
			}
		}
	}
	unsafe {
		if d.live_doc_keys.cap > 0 {
			d.live_doc_keys.free()
		}
		if d.docs.cap > 0 {
			d.docs.free()
		}
		if d.free_docs.cap > 0 {
			d.free_docs.free()
		}
		if d.terms.cap > 0 {
			d.terms.free()
		}
		if d.free_terms.cap > 0 {
			d.free_terms.free()
		}
		if d.tags.cap > 0 {
			d.tags.free()
		}
		if d.free_tags.cap > 0 {
			d.free_tags.free()
		}
	}
	d.doc_map.destroy()
	d.term_buckets.destroy()
	d.tag_buckets.destroy()
	d.live_docs.destroy()
	d.budget.destroy()
	d.az.destroy()
}

fn new_fulltext_state_with_profile(cfg IndexConfig, profile ctext.UnicodeProfile) !&FullTextState {
	cfg.validate()!
	validate_fulltext_profile(profile)!
	mut owned_az := clone_analyzer_config(cfg.analyzer)
	mut data := init_fulltext_data(cfg, owned_az, profile) or {
		free_analyzer_config(mut owned_az)
		return err
	}
	az_fp := data.az.fingerprint()
	mtx := sync.new_mutex()
	return &FullTextState{
		mtx:          mtx
		refs:         1
		closed:       false
		index_id:     next_fulltext_index_id()
		rev:          1
		az_fp:        az_fp
		owned_az_cfg: owned_az
		data:         data
	}
}

fn new_fulltext_state(cfg IndexConfig) !&FullTextState {
	return new_fulltext_state_with_profile(cfg, .u16_0)
}

fn free_fulltext_state(mut st FullTextState) {
	free_fulltext_data(mut st.data)
	free_analyzer_config(mut st.owned_az_cfg)
	st.mtx.destroy()
	unsafe {
		free(st.mtx)
		free(st)
	}
}

fn clone_fulltext_data(src &FullTextData, az_cfg &analyzer.AnalyzerConfig) !FullTextData {
	mut az := analyzer.new_analyzer_with_profile(*az_cfg, src.az.unicode_profile()) or {
		return map_analyzer_err(err)
	}
	mut transferred := false
	defer {
		if !transferred {
			az.destroy()
		}
	}
	mut live_docs := clone_bitmap(&src.live_docs, src.max_containers)!
	defer {
		if !transferred {
			live_docs.destroy()
		}
	}
	doc_pow2 := next_pow2_at_least_4_u64(src.max_docs)
	doc_init := if doc_pow2 < 16 { doc_pow2 } else { 16 }
	mut doc_map := hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  doc_init
		max_cap:      doc_pow2
		max_load_num: 3
		max_load_den: 4
		seed:         src.hash_seed
	}, hash.hash_u64_key, hash.eq_u64)!
	defer {
		if !transferred {
			doc_map.destroy()
		}
	}
	term_pow2 := next_pow2_at_least_4_u64(src.max_terms)
	term_init := if term_pow2 < 16 { term_pow2 } else { 16 }
	mut term_buckets := hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  term_init
		max_cap:      term_pow2
		max_load_num: 3
		max_load_den: 4
		seed:         src.hash_seed
	}, hash.hash_u64_key, hash.eq_u64)!
	defer {
		if !transferred {
			term_buckets.destroy()
		}
	}
	tag_pow2 := next_pow2_at_least_4_u64(src.max_tags)
	tag_init := if tag_pow2 < 16 { tag_pow2 } else { 16 }
	mut tag_buckets := hash.new_hash_map[u64, int](hash.HashMapConfig{
		initial_cap:  tag_init
		max_cap:      tag_pow2
		max_load_num: 3
		max_load_den: 4
		seed:         src.hash_seed
	}, hash.hash_u64_key, hash.eq_u64)!
	defer {
		if !transferred {
			tag_buckets.destroy()
		}
	}
	mut budget := alloc_budget(src.memory_budget_bytes)!
	mut out := FullTextData{
		az:                  az
		ranker:              src.ranker
		positions:           src.positions
		max_docs:            src.max_docs
		max_terms:           src.max_terms
		max_tags:            src.max_tags
		query_limits:        src.query_limits
		max_containers:      src.max_containers
		memory_budget_bytes: src.memory_budget_bytes
		hash_seed:           src.hash_seed
		hb:                  src.hb
		budget:              budget
		live_docs:           live_docs
		live_doc_keys:       []u16{}
		docs:                []DocEntry{}
		free_docs:           []int{}
		doc_map:             doc_map
		terms:               []TermEntry{}
		free_terms:          []int{}
		term_buckets:        term_buckets
		tags:                []TagEntry{}
		free_tags:           []int{}
		tag_buckets:         tag_buckets
		live_doc_count:      src.live_doc_count
		live_term_count:     src.live_term_count
		live_tag_count:      src.live_tag_count
		total_tokens:        src.total_tokens
	}
	transferred = true
	mut ok := false
	defer {
		if !ok {
			free_fulltext_data(mut out)
		}
	}
	out.live_doc_keys = clone_u16s(src.live_doc_keys)
	if src.used_bytes > 0 {
		sync_active_lease_locked(mut out, src.used_bytes)!
	}
	if src.docs.len > 0 {
		out.docs = []DocEntry{cap: src.docs.len}
		unsafe {
			out.docs.flags.set(.noslices)
		}
		for doc in src.docs {
			if !doc.live {
				out.docs << DocEntry{}
				continue
			}
			slot := out.docs.len
			out.docs << DocEntry{
				id:       doc.id
				live:     true
				doc_len:  doc.doc_len
				term_ids: clone_ints(doc.term_ids)
				tag_ids:  clone_ints(doc.tag_ids)
			}
			out.doc_map.set(u64(doc.id), slot)!
		}
	}
	if src.terms.len > 0 {
		out.terms = []TermEntry{cap: src.terms.len}
		unsafe {
			out.terms.flags.set(.noslices)
		}
		for ti in 0 .. src.terms.len {
			if !src.terms[ti].live {
				out.terms << TermEntry{}
				continue
			}
			t_slot := out.terms.len
			tbm := clone_bitmap(&src.terms[ti].doc_bitmap, src.max_containers)!
			old_head := out.term_buckets.get(src.terms[ti].hash) or { -1 }
			out.terms << TermEntry{
				text:           clone_bytes(src.terms[ti].text)
				hash:           src.terms[ti].hash
				next_bucket:    old_head
				live:           true
				doc_bitmap:     tbm
				container_keys: clone_u16s(src.terms[ti].container_keys)
				postings:       []PostingEntry{cap: src.terms[ti].postings.len}
				blocks:         []PostingBlock{cap: src.terms[ti].blocks.len}
			}
			unsafe {
				out.terms[t_slot].postings.flags.set(.noslices)
				out.terms[t_slot].blocks.flags.set(.noslices)
			}
			for pi in 0 .. src.terms[ti].postings.len {
				out.terms[t_slot].postings << PostingEntry{
					doc_id:    src.terms[ti].postings[pi].doc_id
					tf:        src.terms[ti].postings[pi].tf
					doc_len:   src.terms[ti].postings[pi].doc_len
					positions: clone_ints(src.terms[ti].postings[pi].positions)
				}
			}
			for bi in 0 .. src.terms[ti].blocks.len {
				out.terms[t_slot].blocks << src.terms[ti].blocks[bi]
			}
			out.term_buckets.set(src.terms[ti].hash, t_slot)!
		}
	}
	if src.tags.len > 0 {
		out.tags = []TagEntry{cap: src.tags.len}
		unsafe {
			out.tags.flags.set(.noslices)
		}
		for tgi in 0 .. src.tags.len {
			if !src.tags[tgi].live {
				out.tags << TagEntry{}
				continue
			}
			tg_slot := out.tags.len
			tgbm := clone_bitmap(&src.tags[tgi].doc_bitmap, src.max_containers)!
			old_head := out.tag_buckets.get(src.tags[tgi].hash) or { -1 }
			out.tags << TagEntry{
				text:           clone_bytes(src.tags[tgi].text)
				hash:           src.tags[tgi].hash
				next_bucket:    old_head
				live:           true
				doc_bitmap:     tgbm
				container_keys: clone_u16s(src.tags[tgi].container_keys)
			}
			out.tag_buckets.set(src.tags[tgi].hash, tg_slot)!
		}
	}
	ok = true
	return out
}

fn unlink_term_bucket(mut d FullTextData, t_slot int) {
	h := d.terms[t_slot].hash
	head := d.term_buckets.get(h) or { return }
	if head == t_slot {
		nxt := d.terms[t_slot].next_bucket
		if nxt < 0 {
			_ = d.term_buckets.remove(h)
		} else {
			d.term_buckets.set(h, nxt) or { errors.destroy_error(err) }
		}
		return
	}
	mut cur := head
	for cur >= 0 {
		nxt := d.terms[cur].next_bucket
		if nxt == t_slot {
			d.terms[cur].next_bucket = d.terms[t_slot].next_bucket
			return
		}
		cur = nxt
	}
}

fn unlink_tag_bucket(mut d FullTextData, tg_slot int) {
	h := d.tags[tg_slot].hash
	head := d.tag_buckets.get(h) or { return }
	if head == tg_slot {
		nxt := d.tags[tg_slot].next_bucket
		if nxt < 0 {
			_ = d.tag_buckets.remove(h)
		} else {
			d.tag_buckets.set(h, nxt) or { errors.destroy_error(err) }
		}
		return
	}
	mut cur := head
	for cur >= 0 {
		nxt := d.tags[cur].next_bucket
		if nxt == tg_slot {
			d.tags[cur].next_bucket = d.tags[tg_slot].next_bucket
			return
		}
		cur = nxt
	}
}

fn rebuild_posting_blocks_from(postings []PostingEntry, mut blocks []PostingBlock, start_block int) {
	unsafe {
		blocks.flags.set(.noslices)
	}
	n := postings.len
	if n == 0 {
		blocks.clear()
		return
	}
	num_blocks := (n + bmw_block_size - 1) / bmw_block_size
	sb := if start_block < 0 {
		0
	} else if start_block > num_blocks {
		num_blocks
	} else {
		start_block
	}
	if blocks.len > sb {
		blocks.trim(sb)
	}
	for b := sb; b < num_blocks; b++ {
		lo := b * bmw_block_size
		hi := if lo + bmw_block_size < n { lo + bmw_block_size } else { n }
		mut max_tf := postings[lo].tf
		mut min_dl_num := postings[lo].doc_len
		mut min_dl_den := postings[lo].tf
		for i := lo + 1; i < hi; i++ {
			pi_tf := postings[i].tf
			pi_dl := postings[i].doc_len
			if pi_tf > max_tf {
				max_tf = pi_tf
			}
			if u64(pi_dl) * u64(min_dl_den) < u64(min_dl_num) * u64(pi_tf) {
				min_dl_num = pi_dl
				min_dl_den = pi_tf
			}
		}
		blocks << PostingBlock{
			max_doc_id: postings[hi - 1].doc_id
			max_tf:     max_tf
			min_dl_num: min_dl_num
			min_dl_den: min_dl_den
		}
	}
}

fn insert_posting_sorted(mut postings []PostingEntry, mut blocks []PostingBlock, pe PostingEntry) {
	unsafe {
		postings.flags.set(.noslices)
		blocks.flags.set(.noslices)
	}
	n := postings.len
	if n == 0 || postings[n - 1].doc_id < pe.doc_id {
		postings << pe
		if (n % bmw_block_size) == 0 {
			blocks << PostingBlock{
				max_doc_id: pe.doc_id
				max_tf:     pe.tf
				min_dl_num: pe.doc_len
				min_dl_den: pe.tf
			}
		} else {
			bi := blocks.len - 1
			blocks[bi].max_doc_id = pe.doc_id
			if pe.tf > blocks[bi].max_tf {
				blocks[bi].max_tf = pe.tf
			}
			if u64(pe.doc_len) * u64(blocks[bi].min_dl_den) < u64(blocks[bi].min_dl_num) * u64(pe.tf) {
				blocks[bi].min_dl_num = pe.doc_len
				blocks[bi].min_dl_den = pe.tf
			}
		}
		return
	}
	mut lo := 0
	mut hi := n
	for lo < hi {
		mid := lo + (hi - lo) / 2
		if postings[mid].doc_id < pe.doc_id {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	postings << PostingEntry{}
	for i := n; i > lo; i-- {
		postings[i] = postings[i - 1]
	}
	postings[lo] = pe
	rebuild_posting_blocks_from(postings, mut blocks, lo / bmw_block_size)
}

fn remove_posting_sorted(mut postings []PostingEntry, mut blocks []PostingBlock, doc_id DocId) {
	mut lo := 0
	mut hi := postings.len - 1
	for lo <= hi {
		mid := lo + (hi - lo) / 2
		did := postings[mid].doc_id
		if did == doc_id {
			unsafe {
				if postings[mid].positions.cap > 0 {
					postings[mid].positions.free()
				}
			}
			for k := mid; k + 1 < postings.len; k++ {
				postings[k] = postings[k + 1]
			}
			postings.pop()
			rebuild_posting_blocks_from(postings, mut blocks, mid / bmw_block_size)
			return
		}
		if did < doc_id {
			lo = mid + 1
		} else {
			hi = mid - 1
		}
	}
}

fn remove_doc_locked(mut d FullTextData, doc_id DocId) {
	d_slot := d.doc_map.get(u64(doc_id)) or { return }
	old_pos := if d.positions == .with_positions { d.docs[d_slot].doc_len } else { 0 }
	mut removed_bytes := doc_footprint_bytes(d.docs[d_slot].term_ids.len, old_pos, d.docs[d_slot].tag_ids.len)
	for t_slot in d.docs[d_slot].term_ids {
		if !d.terms[t_slot].live {
			continue
		}
		bitmap_remove_tracked(mut d.terms[t_slot].doc_bitmap, mut d.terms[t_slot].container_keys,
			u32(doc_id))
		remove_posting_sorted(mut d.terms[t_slot].postings, mut d.terms[t_slot].blocks,
			doc_id)
		if d.terms[t_slot].doc_bitmap.cardinality() == 0 {
			removed_bytes += u64(d.terms[t_slot].text.len)
			unlink_term_bucket(mut d, t_slot)
			d.terms[t_slot].doc_bitmap.destroy()
			unsafe {
				if d.terms[t_slot].postings.cap > 0 {
					d.terms[t_slot].postings.free()
				}
				if d.terms[t_slot].blocks.cap > 0 {
					d.terms[t_slot].blocks.free()
				}
				if d.terms[t_slot].text.cap > 0 {
					d.terms[t_slot].text.free()
				}
				if d.terms[t_slot].container_keys.cap > 0 {
					d.terms[t_slot].container_keys.free()
				}
			}
			d.terms[t_slot] = TermEntry{}
			unsafe {
				d.free_terms.flags.set(.noslices)
			}
			d.free_terms << t_slot
			d.live_term_count--
		}
	}
	for tg_slot in d.docs[d_slot].tag_ids {
		if !d.tags[tg_slot].live {
			continue
		}
		bitmap_remove_tracked(mut d.tags[tg_slot].doc_bitmap, mut d.tags[tg_slot].container_keys,
			u32(doc_id))
		if d.tags[tg_slot].doc_bitmap.cardinality() == 0 {
			removed_bytes += u64(d.tags[tg_slot].text.len)
			unlink_tag_bucket(mut d, tg_slot)
			d.tags[tg_slot].doc_bitmap.destroy()
			unsafe {
				if d.tags[tg_slot].text.cap > 0 {
					d.tags[tg_slot].text.free()
				}
				if d.tags[tg_slot].container_keys.cap > 0 {
					d.tags[tg_slot].container_keys.free()
				}
			}
			d.tags[tg_slot] = TagEntry{}
			unsafe {
				d.free_tags.flags.set(.noslices)
			}
			d.free_tags << tg_slot
			d.live_tag_count--
		}
	}
	if d.used_bytes >= removed_bytes {
		d.used_bytes -= removed_bytes
	} else {
		d.used_bytes = 0
	}
	d.total_tokens -= u64(d.docs[d_slot].doc_len)
	unsafe {
		if d.docs[d_slot].term_ids.cap > 0 {
			d.docs[d_slot].term_ids.free()
		}
		if d.docs[d_slot].tag_ids.cap > 0 {
			d.docs[d_slot].tag_ids.free()
		}
	}
	d.docs[d_slot] = DocEntry{}
	_ = d.doc_map.remove(u64(doc_id))
	bitmap_remove_tracked(mut d.live_docs, mut d.live_doc_keys, u32(doc_id))
	unsafe {
		d.free_docs.flags.set(.noslices)
	}
	d.free_docs << d_slot
	d.live_doc_count--
}

fn prepare_doc_locked(mut st FullTextState, doc Document, is_upsert bool) !PreparedDoc {
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'index is closed')
	}
	if st.rev == max_u64 {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fulltext revision counter exhausted')
	}
	d := &st.data
	exists := d.doc_map.contains(u64(doc.id))
	if !is_upsert && exists {
		return errors.new_literal(err_duplicate_doc, .conflict, 'duplicate doc_id in fulltext index')
	}
	if !exists && (d.live_doc_count >= d.max_docs || d.live_doc_count >= fulltext_max_map_entries) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fulltext max_docs exceeded')
	}
	if !can_add_to_bitmap(&d.live_docs, d.live_doc_keys, u32(doc.id), d.max_containers) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fulltext max_containers exceeded')
	}
	validate_utf8_str(doc.body)!
	for tag in doc.tags {
		validate_utf8_str(tag)!
		if tag.len == 0 {
			return errors.new_literal(err_invalid_query, .invalid_input, 'document tag must not be empty')
		}
	}

	mut ts := d.az.analyze(doc.body) or { return map_analyzer_err(err) }
	defer {
		ts.destroy()
	}

	mut pterms := []PreparedTerm{cap: ts.len()}
	mut ptags := [][]u8{cap: doc.tags.len}
	unsafe {
		pterms.flags.set(.noslices)
		ptags.flags.set(.noslices)
	}
	mut ok := false
	defer {
		if !ok {
			for mut pt in pterms {
				unsafe {
					if pt.text.cap > 0 {
						pt.text.free()
					}
					if pt.positions.cap > 0 {
						pt.positions.free()
					}
				}
			}
			unsafe {
				pterms.free()
			}
			for i in 0 .. ptags.len {
				unsafe {
					if ptags[i].cap > 0 {
						ptags[i].free()
					}
				}
			}
			unsafe {
				ptags.clear()
				ptags.free()
			}
		}
	}

	// Group analyzed tokens into unique PreparedTerms.
	for i in 0 .. ts.len() {
		tb := ts.term_bytes(i)!
		pos1 := ts.position(i)! + 1
		mut found := -1
		for j in 0 .. pterms.len {
			if bytes_equal(pterms[j].text, tb) {
				found = j
				break
			}
		}
		if found >= 0 {
			pterms[found].tf++
			if d.positions == .with_positions {
				unsafe {
					pterms[found].positions.flags.set(.noslices)
				}
				pterms[found].positions << pos1
			}
		} else {
			mut pos_arr := []int{}
			if d.positions == .with_positions {
				pos_arr = []int{len: 1, cap: 2}
				unsafe {
					pos_arr.flags.set(.noslices)
				}
				pos_arr[0] = pos1
			}
			pterms << PreparedTerm{
				text:      clone_bytes(tb)
				tf:        1
				positions: pos_arr
			}
		}
	}

	// Deduplicate tags.
	for tag in doc.tags {
		tb := unsafe { tag.str.vbytes(tag.len) }
		mut dup := false
		for existing in ptags {
			if bytes_equal(existing, tb) {
				dup = true
				break
			}
		}
		if !dup {
			ptags << clone_bytes(tb)
		}
	}

	// Preflight term/tag counts, container capacity, and retained UTF-8 dict bytes.
	mut new_terms_cnt := 0
	mut added_dict_bytes := u64(0)
	for pt in pterms {
		t_slot := d.find_term_index_bytes(pt.text)
		if t_slot < 0 {
			new_terms_cnt++
			added_dict_bytes += u64(pt.text.len)
		} else if !can_add_to_bitmap(&d.terms[t_slot].doc_bitmap, d.terms[t_slot].container_keys,
			u32(doc.id), d.max_containers) {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fulltext max_containers exceeded')
		}
	}
	mut new_tags_cnt := 0
	for ptg in ptags {
		tg_slot := d.find_tag_index_bytes(ptg)
		if tg_slot < 0 {
			new_tags_cnt++
			added_dict_bytes += u64(ptg.len)
		} else if !can_add_to_bitmap(&d.tags[tg_slot].doc_bitmap, d.tags[tg_slot].container_keys,
			u32(doc.id), d.max_containers) {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fulltext max_containers exceeded')
		}
	}

	mut reclaimed_terms := 0
	mut reclaimed_tags := 0
	mut old_doc_bytes := u64(0)
	mut reclaimed_dict_bytes := u64(0)
	if exists {
		old_slot := d.doc_map.get(u64(doc.id)) or { -1 }
		if old_slot >= 0 {
			old_doc := d.docs[old_slot]
			old_pos := if d.positions == .with_positions { old_doc.doc_len } else { 0 }
			old_doc_bytes = doc_footprint_bytes(old_doc.term_ids.len, old_pos, old_doc.tag_ids.len)
			for t_slot in old_doc.term_ids {
				if d.terms[t_slot].live && d.terms[t_slot].doc_bitmap.cardinality() == 1 {
					mut in_new := false
					for pt in pterms {
						if bytes_equal(d.terms[t_slot].text, pt.text) {
							in_new = true
							break
						}
					}
					if !in_new {
						reclaimed_terms++
						reclaimed_dict_bytes += u64(d.terms[t_slot].text.len)
					}
				}
			}
			for tg_slot in old_doc.tag_ids {
				if d.tags[tg_slot].live && d.tags[tg_slot].doc_bitmap.cardinality() == 1 {
					mut in_new := false
					for ptg in ptags {
						if bytes_equal(d.tags[tg_slot].text, ptg) {
							in_new = true
							break
						}
					}
					if !in_new {
						reclaimed_tags++
						reclaimed_dict_bytes += u64(d.tags[tg_slot].text.len)
					}
				}
			}
		}
	}
	net_terms := d.live_term_count + new_terms_cnt - reclaimed_terms
	if net_terms > d.max_terms || net_terms > fulltext_max_map_entries {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fulltext max_terms exceeded')
	}
	net_tags := d.live_tag_count + new_tags_cnt - reclaimed_tags
	if net_tags > d.max_tags || net_tags > fulltext_max_map_entries {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fulltext max_tags exceeded')
	}

	pos_cnt := if d.positions == .with_positions { ts.len() } else { 0 }
	new_doc_bytes := doc_footprint_bytes(pterms.len, pos_cnt, ptags.len)
	add_total := d.used_bytes + new_doc_bytes + added_dict_bytes
	sub_total := old_doc_bytes + reclaimed_dict_bytes
	new_total_bytes := if add_total > sub_total { add_total - sub_total } else { u64(0) }
	mut lease := resources.Lease{}
	mut has_lease := false
	if new_total_bytes > d.used_bytes {
		delta := new_total_bytes - d.used_bytes
		lease = st.data.budget.acquire(delta) or {
			errors.destroy_error(err)
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'fulltext memory_budget_bytes exceeded')
		}
		has_lease = true
	}

	ok = true
	return PreparedDoc{
		doc_id:      doc.id
		doc_len:     ts.len()
		terms:       pterms
		tags:        ptags
		lease:       lease
		has_lease:   has_lease
		new_bytes:   new_total_bytes
		is_upsert:   is_upsert
		index_id:    st.index_id
		expected_rv: st.rev
		initialized: true
	}
}

fn commit_prepared_locked(mut st FullTextState, mut p PreparedDoc) ! {
	if st.closed {
		return errors.new_literal(err_closed, .closed, 'index is closed')
	}
	if p.index_id != st.index_id || p.expected_rv != st.rev {
		return errors.new_literal(err_invalid_query, .conflict, 'prepared doc is stale or belongs to another index')
	}
	mut d := &st.data
	if p.is_upsert && d.doc_map.contains(u64(p.doc_id)) {
		remove_doc_locked(mut d, p.doc_id)
	}
	if p.has_lease {
		p.lease.close()
		p.has_lease = false
	}
	sync_active_lease_locked(mut d, p.new_bytes)!

	mut term_ids := []int{cap: p.terms.len}
	mut tag_ids := []int{cap: p.tags.len}
	unsafe {
		term_ids.flags.set(.noslices)
		tag_ids.flags.set(.noslices)
	}
	mut ok := false
	defer {
		if !ok {
			unsafe {
				term_ids.free()
				tag_ids.free()
			}
		}
	}

	for mut pt in p.terms {
		mut t_slot := d.find_term_index_bytes(pt.text)
		if t_slot < 0 {
			bm := bitset.new_bitmap(bitset.BitmapConfig{
				max_containers: d.max_containers
			}) or { return map_bitset_err(err) }
			h := d.hb.hash_bytes(pt.text)
			old_head := d.term_buckets.get(h) or { -1 }
			entry := TermEntry{
				text:           pt.text
				hash:           h
				next_bucket:    old_head
				live:           true
				doc_bitmap:     bm
				container_keys: []u16{}
				postings:       []PostingEntry{cap: 4}
				blocks:         []PostingBlock{}
			}
			pt.text = []u8{}
			if d.free_terms.len > 0 {
				t_slot = d.free_terms[d.free_terms.len - 1]
				d.free_terms.pop()
				d.terms[t_slot] = entry
			} else {
				t_slot = d.terms.len
				unsafe {
					d.terms.flags.set(.noslices)
				}
				d.terms << entry
			}
			d.term_buckets.set(h, t_slot)!
			d.live_term_count++
		} else {
			unsafe {
				if pt.text.cap > 0 {
					pt.text.free()
				}
			}
			pt.text = []u8{}
		}
		bitmap_add_tracked(mut d.terms[t_slot].doc_bitmap, mut d.terms[t_slot].container_keys,
			u32(p.doc_id))!
		insert_posting_sorted(mut d.terms[t_slot].postings, mut d.terms[t_slot].blocks,
			PostingEntry{
				doc_id:    p.doc_id
				tf:        pt.tf
				doc_len:   p.doc_len
				positions: pt.positions
			})
		pt.positions = []int{}
		term_ids << t_slot
	}

	for mut ptg in p.tags {
		mut tg_slot := d.find_tag_index_bytes(ptg)
		if tg_slot < 0 {
			bm := bitset.new_bitmap(bitset.BitmapConfig{
				max_containers: d.max_containers
			}) or { return map_bitset_err(err) }
			h := d.hb.hash_bytes(ptg)
			old_head := d.tag_buckets.get(h) or { -1 }
			entry := TagEntry{
				text:           ptg
				hash:           h
				next_bucket:    old_head
				live:           true
				doc_bitmap:     bm
				container_keys: []u16{}
			}
			ptg = []u8{}
			if d.free_tags.len > 0 {
				tg_slot = d.free_tags[d.free_tags.len - 1]
				d.free_tags.pop()
				d.tags[tg_slot] = entry
			} else {
				tg_slot = d.tags.len
				unsafe {
					d.tags.flags.set(.noslices)
				}
				d.tags << entry
			}
			d.tag_buckets.set(h, tg_slot)!
			d.live_tag_count++
		} else {
			unsafe {
				if ptg.cap > 0 {
					ptg.free()
				}
			}
			ptg = []u8{}
		}
		bitmap_add_tracked(mut d.tags[tg_slot].doc_bitmap, mut d.tags[tg_slot].container_keys,
			u32(p.doc_id))!
		tag_ids << tg_slot
	}

	mut d_slot := 0
	if d.free_docs.len > 0 {
		d_slot = d.free_docs[d.free_docs.len - 1]
		d.free_docs.pop()
		d.docs[d_slot] = DocEntry{
			id:       p.doc_id
			live:     true
			doc_len:  p.doc_len
			term_ids: []int{}
			tag_ids:  []int{}
		}
	} else {
		d_slot = d.docs.len
		unsafe {
			d.docs.flags.set(.noslices)
		}
		d.docs << DocEntry{
			id:       p.doc_id
			live:     true
			doc_len:  p.doc_len
			term_ids: []int{}
			tag_ids:  []int{}
		}
	}
	d.doc_map.set(u64(p.doc_id), d_slot)!
	bitmap_add_tracked(mut d.live_docs, mut d.live_doc_keys, u32(p.doc_id))!
	d.docs[d_slot].term_ids = term_ids
	d.docs[d_slot].tag_ids = tag_ids
	ok = true
	d.live_doc_count++
	d.total_tokens += u64(p.doc_len)
	st.rev++

	unsafe {
		if p.terms.cap > 0 {
			p.terms.free()
		}
		if p.tags.cap > 0 {
			p.tags.free()
		}
	}
	p.terms = []PreparedTerm{}
	p.tags = [][]u8{}
	p.doc_id = 0
	p.doc_len = 0
	p.new_bytes = 0
	p.index_id = 0
	p.expected_rv = 0
	p.initialized = false
}
