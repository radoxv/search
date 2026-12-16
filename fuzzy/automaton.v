// Levenshtein automaton (k <= 2) intersected with a path-compressed u32 symbol trie
// supporting .bytes, .codepoints, and .graphemes with explicit state-budget truncation.
module fuzzy

import base.context as bctx
import base.errors
import codec.text as ctext
import sync
import sync.stdatomic

// Maximum edit distance supported by the parametric Levenshtein automaton.
pub const automaton_max_distance = 2

// AutomatonSearchOptions configures top-k cap, maximum edit distance (0..2), and
// explicit automaton state-expansion budget. Zero value fails closed.
pub struct AutomatonSearchOptions {
pub:
	top_k        int
	max_distance int
	max_states   int
}

// validate checks top_k >= 1, 0 <= max_distance <= 2, and max_states >= 1.
pub fn (o AutomatonSearchOptions) validate() ! {
	if o.top_k < 1 {
		return errors.new_literal(err_invalid_query, .invalid_input, 'automaton top_k must be >= 1')
	}
	if o.max_distance < 0 || o.max_distance > automaton_max_distance {
		return errors.new_literal(err_invalid_query, .invalid_input, 'automaton max_distance must be in 0..2')
	}
	if o.max_states < 1 {
		return errors.new_literal(err_invalid_query, .invalid_input, 'automaton max_states must be >= 1')
	}
}

// AutomatonSearchResult owns sorted top-k SearchHits, matched term bytes, and explicit
// truncation/state-budget telemetry. Call destroy() idempotently under -gc none.
pub struct AutomatonSearchResult {
mut:
	hits           []SearchHit
	spans          []HitSpan
	term_buf       []u8
	states_visited int
	total_matched  int
	truncated      bool
	final_thr      int
	rev            u64
	initialized    bool
}

// is_valid reports whether r was produced by a valid search and not destroyed.
pub fn (r &AutomatonSearchResult) is_valid() bool {
	return r.initialized
}

// len returns the number of top-k hits retained (<= top_k).
pub fn (r &AutomatonSearchResult) len() int {
	if !r.initialized {
		return 0
	}
	return r.hits.len
}

// states_visited returns the number of trie/automaton states expanded during search.
pub fn (r &AutomatonSearchResult) states_visited() int {
	if !r.initialized {
		return 0
	}
	return r.states_visited
}

// is_truncated reports whether traversal stopped early due to hitting max_states.
// When false, hits represent 100% exact top-k Levenshtein results.
pub fn (r &AutomatonSearchResult) is_truncated() bool {
	if !r.initialized {
		return false
	}
	return r.truncated
}

// total_matched returns the count of matching vocabulary terms encountered during search.
pub fn (r &AutomatonSearchResult) total_matched() int {
	if !r.initialized {
		return 0
	}
	return r.total_matched
}

// final_threshold returns the active distance threshold at search completion.
pub fn (r &AutomatonSearchResult) final_threshold() int {
	if !r.initialized {
		return 0
	}
	return r.final_thr
}

// snapshot_rev returns the index revision observed when this result was computed.
pub fn (r &AutomatonSearchResult) snapshot_rev() u64 {
	if !r.initialized {
		return 0
	}
	return r.rev
}

// at returns the SearchHit at index, failing with err_not_found if out of range.
pub fn (r &AutomatonSearchResult) at(index int) !SearchHit {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'automaton search result is uninitialized')
	}
	if index < 0 || index >= r.hits.len {
		return errors.new_literal(err_not_found, .not_found, 'automaton hit index out of bounds')
	}
	return r.hits[index]
}

// hits_view returns a borrowed zero-copy slice of sorted hits valid until destroy().
pub fn (r &AutomatonSearchResult) hits_view() []SearchHit {
	if !r.initialized {
		return []SearchHit{}
	}
	return r.hits
}

// term_bytes returns a borrowed zero-copy UTF-8 byte view of the analyzed term for hit index.
pub fn (r &AutomatonSearchResult) term_bytes(index int) ![]u8 {
	if !r.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'automaton search result is uninitialized')
	}
	if index < 0 || index >= r.spans.len {
		return errors.new_literal(err_not_found, .not_found, 'automaton hit index out of bounds')
	}
	sp := r.spans[index]
	return r.term_buf[sp.off..sp.off + sp.len]
}

// term_str returns a borrowed zero-copy NUL-terminated string view of the analyzed term.
pub fn (r &AutomatonSearchResult) term_str(index int) !string {
	raw := r.term_bytes(index)!
	if raw.len == 0 {
		return ''
	}
	return unsafe { tos(raw.data, raw.len) }
}

// destroy frees owned hit and term buffers. Strictly idempotent under -gc none.
pub fn (mut r AutomatonSearchResult) destroy() {
	if !r.initialized {
		return
	}
	unsafe {
		if r.hits.cap > 0 {
			r.hits.free()
		}
		if r.spans.cap > 0 {
			r.spans.free()
		}
		if r.term_buf.cap > 0 {
			r.term_buf.free()
		}
	}
	r.hits = []SearchHit{}
	r.spans = []HitSpan{}
	r.term_buf = []u8{}
	r.states_visited = 0
	r.total_matched = 0
	r.truncated = false
	r.final_thr = 0
	r.rev = 0
	r.initialized = false
}

struct TrieNode {
mut:
	edge_off     int
	edge_len     int
	parent       int
	first_child  int
	next_sibling int
	term_head    int
	live         bool
}

struct TrieData {
mut:
	nodes         []TrieNode
	free_nodes    []int
	edge_syms     []u32
	root_ascii    []int
	slot_node     []int
	slot_next     []int
	live_nodes    int
	live_edge_u32 int
	dead_edge_u32 int
	cluster_epoch u64
}

struct TrieState {
mut:
	base FuzzyState
	trie TrieData
}

fn init_trie_data() TrieData {
	mut nodes := []TrieNode{cap: 16}
	mut free_nodes := []int{}
	mut edge_syms := []u32{cap: 64}
	mut root_ascii := []int{len: 256, cap: 256, init: -1}
	mut slot_node := []int{}
	mut slot_next := []int{}
	unsafe {
		nodes.flags.set(.noslices)
		free_nodes.flags.set(.noslices)
		edge_syms.flags.set(.noslices)
		slot_node.flags.set(.noslices)
		slot_next.flags.set(.noslices)
	}
	nodes << TrieNode{
		edge_off:     0
		edge_len:     0
		parent:       -1
		first_child:  -1
		next_sibling: -1
		term_head:    -1
		live:         true
	}
	return TrieData{
		nodes:         nodes
		free_nodes:    free_nodes
		edge_syms:     edge_syms
		root_ascii:    root_ascii
		slot_node:     slot_node
		slot_next:     slot_next
		live_nodes:    1
		live_edge_u32: 0
		dead_edge_u32: 0
		cluster_epoch: 0
	}
}

fn free_trie_data(mut t TrieData) {
	unsafe {
		if t.nodes.cap > 0 {
			t.nodes.free()
		}
		if t.free_nodes.cap > 0 {
			t.free_nodes.free()
		}
		if t.edge_syms.cap > 0 {
			t.edge_syms.free()
		}
		if t.root_ascii.cap > 0 {
			t.root_ascii.free()
		}
		if t.slot_node.cap > 0 {
			t.slot_node.free()
		}
		if t.slot_next.cap > 0 {
			t.slot_next.free()
		}
	}
	t.nodes = []TrieNode{}
	t.free_nodes = []int{}
	t.edge_syms = []u32{}
	t.root_ascii = []int{}
	t.slot_node = []int{}
	t.slot_next = []int{}
}

fn (t &TrieData) footprint_bytes() u64 {
	// Exclude root node (index 0) so empty index has 0 aux bytes.
	non_root := if t.live_nodes > 1 { u64(t.live_nodes - 1) } else { u64(0) }
	return non_root * u64(48) + u64(t.live_edge_u32) * u64(4)
}

fn (mut t TrieData) ensure_slot_arrays(slot_idx int) {
	for t.slot_node.len <= slot_idx {
		t.slot_node << -1
		t.slot_next << -1
	}
}

fn (mut t TrieData) alloc_node(edge_off int, edge_len int, parent int) int {
	node := TrieNode{
		edge_off:     edge_off
		edge_len:     edge_len
		parent:       parent
		first_child:  -1
		next_sibling: -1
		term_head:    -1
		live:         true
	}
	t.live_nodes++
	if t.free_nodes.len > 0 {
		idx := t.free_nodes[t.free_nodes.len - 1]
		_ = t.free_nodes.pop()
		t.nodes[idx] = node
		return idx
	}
	idx := t.nodes.len
	t.nodes << node
	return idx
}

fn (mut t TrieData) insert_child_sorted(parent_idx int, child_idx int) {
	first_sym := t.edge_syms[t.nodes[child_idx].edge_off]
	if parent_idx == 0 && first_sym < 256 {
		t.root_ascii[int(first_sym)] = child_idx
	}
	mut prev := -1
	mut cur := t.nodes[parent_idx].first_child
	for cur >= 0 {
		csym := t.edge_syms[t.nodes[cur].edge_off]
		if csym > first_sym {
			break
		}
		prev = cur
		cur = t.nodes[cur].next_sibling
	}
	t.nodes[child_idx].parent = parent_idx
	t.nodes[child_idx].next_sibling = cur
	if prev < 0 {
		t.nodes[parent_idx].first_child = child_idx
	} else {
		t.nodes[prev].next_sibling = child_idx
	}
}

fn (mut t TrieData) replace_child_in_parent(parent_idx int, old_child int, new_child int) {
	first_sym := t.edge_syms[t.nodes[new_child].edge_off]
	if parent_idx == 0 && first_sym < 256 {
		t.root_ascii[int(first_sym)] = new_child
	}
	t.nodes[new_child].parent = parent_idx
	t.nodes[new_child].next_sibling = t.nodes[old_child].next_sibling
	if t.nodes[parent_idx].first_child == old_child {
		t.nodes[parent_idx].first_child = new_child
		return
	}
	mut cur := t.nodes[parent_idx].first_child
	for cur >= 0 {
		if t.nodes[cur].next_sibling == old_child {
			t.nodes[cur].next_sibling = new_child
			return
		}
		cur = t.nodes[cur].next_sibling
	}
}

fn (mut t TrieData) unlink_child(parent_idx int, child_idx int) {
	first_sym := t.edge_syms[t.nodes[child_idx].edge_off]
	if parent_idx == 0 && first_sym < 256 && t.root_ascii[int(first_sym)] == child_idx {
		t.root_ascii[int(first_sym)] = -1
	}
	if t.nodes[parent_idx].first_child == child_idx {
		t.nodes[parent_idx].first_child = t.nodes[child_idx].next_sibling
		return
	}
	mut cur := t.nodes[parent_idx].first_child
	for cur >= 0 {
		if t.nodes[cur].next_sibling == child_idx {
			t.nodes[cur].next_sibling = t.nodes[child_idx].next_sibling
			return
		}
		cur = t.nodes[cur].next_sibling
	}
}

fn (t &TrieData) find_child(parent_idx int, sym u32) int {
	if parent_idx == 0 && sym < 256 {
		return t.root_ascii[int(sym)]
	}
	mut cur := t.nodes[parent_idx].first_child
	for cur >= 0 {
		csym := t.edge_syms[t.nodes[cur].edge_off]
		if csym == sym {
			return cur
		}
		if csym > sym {
			return -1
		}
		cur = t.nodes[cur].next_sibling
	}
	return -1
}

fn (mut t TrieData) attach_slot(node_idx int, slot_idx int) {
	t.ensure_slot_arrays(slot_idx)
	t.slot_next[slot_idx] = t.nodes[node_idx].term_head
	t.nodes[node_idx].term_head = slot_idx
	t.slot_node[slot_idx] = node_idx
}

fn (mut t TrieData) insert_slot(slot_idx int, syms []u32) {
	mut cur := 0
	mut pos := 0
	n := syms.len
	for pos < n {
		child := t.find_child(cur, syms[pos])
		if child < 0 {
			edge_off := t.edge_syms.len
			rem := n - pos
			for i in pos .. n {
				t.edge_syms << syms[i]
			}
			t.live_edge_u32 += rem
			leaf := t.alloc_node(edge_off, rem, cur)
			t.insert_child_sorted(cur, leaf)
			t.attach_slot(leaf, slot_idx)
			return
		}
		c_off := t.nodes[child].edge_off
		c_len := t.nodes[child].edge_len
		mut lcp := 1
		for lcp < c_len && pos + lcp < n && t.edge_syms[c_off + lcp] == syms[pos + lcp] {
			lcp++
		}
		if lcp == c_len {
			pos += lcp
			cur = child
			continue
		}
		// Split child edge at lcp: mid gets [c_off .. c_off + lcp], child keeps suffix.
		mid := t.alloc_node(c_off, lcp, cur)
		t.replace_child_in_parent(cur, child, mid)
		t.nodes[child].edge_off = c_off + lcp
		t.nodes[child].edge_len = c_len - lcp
		t.nodes[child].next_sibling = -1
		t.insert_child_sorted(mid, child)
		pos += lcp
		if pos == n {
			t.attach_slot(mid, slot_idx)
			return
		}
		edge_off := t.edge_syms.len
		rem := n - pos
		for i in pos .. n {
			t.edge_syms << syms[i]
		}
		t.live_edge_u32 += rem
		leaf := t.alloc_node(edge_off, rem, mid)
		t.insert_child_sorted(mid, leaf)
		t.attach_slot(leaf, slot_idx)
		return
	}
	t.attach_slot(cur, slot_idx)
}

fn (mut t TrieData) remove_slot(slot_idx int) {
	if slot_idx < 0 || slot_idx >= t.slot_node.len {
		return
	}
	node_idx := t.slot_node[slot_idx]
	if node_idx < 0 {
		return
	}
	// Unlink slot_idx from terminal chain.
	mut prev := -1
	mut cur := t.nodes[node_idx].term_head
	for cur >= 0 {
		if cur == slot_idx {
			if prev < 0 {
				t.nodes[node_idx].term_head = t.slot_next[cur]
			} else {
				t.slot_next[prev] = t.slot_next[cur]
			}
			break
		}
		prev = cur
		cur = t.slot_next[cur]
	}
	t.slot_node[slot_idx] = -1
	t.slot_next[slot_idx] = -1

	// Prune dead non-root leaves upward.
	mut n_idx := node_idx
	for n_idx > 0 {
		if t.nodes[n_idx].term_head >= 0 || t.nodes[n_idx].first_child >= 0 {
			break
		}
		p_idx := t.nodes[n_idx].parent
		t.unlink_child(p_idx, n_idx)
		elen := t.nodes[n_idx].edge_len
		t.live_edge_u32 -= elen
		t.dead_edge_u32 += elen
		t.nodes[n_idx] = TrieNode{
			parent:       -1
			first_child:  -1
			next_sibling: -1
			term_head:    -1
		}
		t.free_nodes << n_idx
		t.live_nodes--
		n_idx = p_idx
	}
}

fn (mut t TrieData) rebuild_from_data(d &FuzzyData) {
	t.nodes.clear()
	t.free_nodes.clear()
	t.edge_syms.clear()
	for i in 0 .. 256 {
		t.root_ascii[i] = -1
	}
	for i in 0 .. t.slot_node.len {
		t.slot_node[i] = -1
		t.slot_next[i] = -1
	}
	t.nodes << TrieNode{
		edge_off:     0
		edge_len:     0
		parent:       -1
		first_child:  -1
		next_sibling: -1
		term_head:    -1
		live:         true
	}
	t.live_nodes = 1
	t.live_edge_u32 = 0
	t.dead_edge_u32 = 0
	mut tmp := []u32{cap: 32}
	unsafe { tmp.flags.set(.noslices) }
	for slot_idx, sl in d.slots {
		if !sl.live {
			continue
		}
		extract_slot_syms_into(d, slot_idx, mut tmp)
		t.insert_slot(slot_idx, tmp)
	}
	unsafe { tmp.free() }
	t.cluster_epoch = d.cluster_epoch
}

// Pack up to 5 banded DP column entries (indices 0..2k, each in 0..3) into 40 bits of u64.
@[inline]
fn col_get(packed u64, j int) u8 {
	return u8((packed >> u64(j * 8)) & u64(0xff))
}

@[inline]
fn col_set(packed u64, j int, v u8) u64 {
	shift := u64(j * 8)
	return (packed & ~(u64(0xff) << shift)) | (u64(v) << shift)
}

fn init_automaton_col(m int, k int) u64 {
	lim := u8(k + 1)
	w := 2 * k + 1
	mut packed := u64(0)
	for j in 0 .. w {
		i := j - k
		v := if i < 0 || i > m {
			lim
		} else if i > k {
			lim
		} else {
			u8(i)
		}
		packed = col_set(packed, j, v)
	}
	return packed
}

struct TrieDfsFrame {
	node_idx int
	depth    int
	col      u64
	min_v    u8
}

fn build_automaton_result(d &FuzzyData, mut heap []HeapEntry, states_visited int, total_matched int, truncated bool, final_thr int, rev u64) AutomatonSearchResult {
	k := heap.len
	if k == 0 {
		return AutomatonSearchResult{
			hits:           []SearchHit{}
			spans:          []HitSpan{}
			term_buf:       []u8{}
			states_visited: states_visited
			total_matched:  total_matched
			truncated:      truncated
			final_thr:      final_thr
			rev:            rev
			initialized:    true
		}
	}
	mut ordered := []HeapEntry{len: k, cap: k}
	defer {
		unsafe { ordered.free() }
	}
	mut rem := k
	for rem > 0 {
		ordered[rem - 1] = heap[0]
		rem--
		if rem > 0 {
			heap[0] = heap[rem]
			heap_sift_down(mut heap, 0, rem, d.tie_break)
		}
	}
	mut total_term_bytes := 0
	for e in ordered {
		total_term_bytes += d.slots[e.slot_idx].byte_len + 1
	}
	mut hits := []SearchHit{cap: k}
	mut spans := []HitSpan{cap: k}
	mut term_buf := []u8{cap: total_term_bytes}
	unsafe {
		hits.flags.set(.noslices)
		spans.flags.set(.noslices)
		term_buf.flags.set(.noslices)
	}
	for e in ordered {
		sl := d.slots[e.slot_idx]
		off := term_buf.len
		for i in 0 .. sl.byte_len {
			term_buf << d.term_buf[sl.byte_off + i]
		}
		term_buf << u8(0)
		hits << SearchHit{
			term_id:  e.term_id
			distance: e.distance
			unit_len: sl.unit_len
		}
		spans << HitSpan{
			off: off
			len: sl.byte_len
		}
	}
	return AutomatonSearchResult{
		hits:           hits
		spans:          spans
		term_buf:       term_buf
		states_visited: states_visited
		total_matched:  total_matched
		truncated:      truncated
		final_thr:      final_thr
		rev:            rev
		initialized:    true
	}
}

fn search_trie_locked(d &FuzzyData, t &TrieData, ctx &bctx.Context, q_syms []u32, opts AutomatonSearchOptions, rev u64) !AutomatonSearchResult {
	if d.live_term_count == 0 {
		return AutomatonSearchResult{
			hits:           []SearchHit{}
			spans:          []HitSpan{}
			term_buf:       []u8{}
			states_visited: 0
			total_matched:  0
			truncated:      false
			final_thr:      opts.max_distance
			rev:            rev
			initialized:    true
		}
	}
	m := q_syms.len
	k := opts.max_distance
	w := 2 * k + 1

	heap_cap := if opts.top_k < d.live_term_count { opts.top_k } else { d.live_term_count }
	mut heap := []HeapEntry{cap: heap_cap}
	mut stack := []TrieDfsFrame{cap: 128}
	unsafe {
		heap.flags.set(.noslices)
		stack.flags.set(.noslices)
	}
	defer {
		unsafe {
			if heap.cap > 0 {
				heap.free()
			}
			if stack.cap > 0 {
				stack.free()
			}
		}
	}

	init_col := init_automaton_col(m, k)
	stack << TrieDfsFrame{
		node_idx: 0
		depth:    0
		col:      init_col
		min_v:    u8(0)
	}

	mut cur_thresh := k
	mut states_visited := 0
	mut total_matched := 0
	mut truncated := false

	for stack.len > 0 {
		if states_visited >= opts.max_states {
			truncated = true
			break
		}
		if (states_visited & 255) == 255 {
			check_ctx(ctx)!
		}
		frame := stack[stack.len - 1]
		_ = stack.pop()
		states_visited++

		if int(frame.min_v) > cur_thresh {
			continue
		}

		// Check terminal match at this node.
		node := t.nodes[frame.node_idx]
		if node.term_head >= 0 {
			j_m := m - (frame.depth - k)
			if j_m >= 0 && j_m < w {
				dist := int(col_get(frame.col, j_m))
				if dist <= cur_thresh {
					mut sl_idx := node.term_head
					for sl_idx >= 0 {
						sl := d.slots[sl_idx]
						if sl.live {
							total_matched++
							if heap.len < opts.top_k {
								heap_insert_topk(mut heap, opts.top_k, HeapEntry{
									term_id:  sl.id
									distance: dist
									slot_idx: sl_idx
								}, d.tie_break)
								if heap.len == opts.top_k {
									cur_thresh = heap[0].distance
								}
							} else {
								worst := heap[0]
								if dist < worst.distance || (dist == worst.distance
									&& id_beats(sl.id, worst.term_id, d.tie_break)) {
									heap_insert_topk(mut heap, opts.top_k, HeapEntry{
										term_id:  sl.id
										distance: dist
										slot_idx: sl_idx
									}, d.tie_break)
									cur_thresh = heap[0].distance
								}
							}
						}
						sl_idx = t.slot_next[sl_idx]
					}
				}
			}
		}

		if node.first_child < 0 {
			continue
		}

		// If min_v == cur_thresh, all edits are exhausted: only edges starting with a symbol
		// q[depth - k + j] where col[j] == cur_thresh can possibly survive!
		if int(frame.min_v) == cur_thresh {
			mut allowed := [5]u32{}
			mut allowed_n := 0
			for j in 0 .. w {
				if int(col_get(frame.col, j)) == cur_thresh {
					qi := frame.depth - k + j
					if qi >= 0 && qi < m {
						sym := q_syms[qi]
						mut dup := false
						for ai in 0 .. allowed_n {
							if allowed[ai] == sym {
								dup = true
								break
							}
						}
						if !dup {
							allowed[allowed_n] = sym
							allowed_n++
						}
					}
				}
			}
			if allowed_n == 0 {
				continue
			}
			// Sort the <= 5 allowed symbols ascending for single-pass sibling traversal.
			for a := 1; a < allowed_n; a++ {
				key := allowed[a]
				mut b := a - 1
				for b >= 0 && allowed[b] > key {
					allowed[b + 1] = allowed[b]
					b--
				}
				allowed[b + 1] = key
			}

			if frame.node_idx == 0 {
				// Use O(1) root_ascii table for ASCII allowed symbols, fallback scan for >= 256.
				mut need_scan := false
				for ai in 0 .. allowed_n {
					sym := allowed[ai]
					if sym < 256 {
						c_idx := t.root_ascii[int(sym)]
						if c_idx >= 0 {
							push_edge_transition(t, c_idx, frame.depth, frame.col, frame.min_v,
								q_syms, k, cur_thresh, mut stack)
						}
					} else {
						need_scan = true
					}
				}
				if need_scan {
					mut c_idx := node.first_child
					mut ai := 0
					for ai < allowed_n && allowed[ai] < 256 {
						ai++
					}
					for c_idx >= 0 && ai < allowed_n {
						csym := t.edge_syms[t.nodes[c_idx].edge_off]
						if csym < allowed[ai] {
							c_idx = t.nodes[c_idx].next_sibling
						} else if csym == allowed[ai] {
							push_edge_transition(t, c_idx, frame.depth, frame.col, frame.min_v,
								q_syms, k, cur_thresh, mut stack)
							c_idx = t.nodes[c_idx].next_sibling
							ai++
						} else {
							ai++
						}
					}
				}
			} else {
				mut c_idx := node.first_child
				mut ai := 0
				for c_idx >= 0 && ai < allowed_n {
					csym := t.edge_syms[t.nodes[c_idx].edge_off]
					if csym < allowed[ai] {
						c_idx = t.nodes[c_idx].next_sibling
					} else if csym == allowed[ai] {
						push_edge_transition(t, c_idx, frame.depth, frame.col, frame.min_v,
							q_syms, k, cur_thresh, mut stack)
						c_idx = t.nodes[c_idx].next_sibling
						ai++
					} else {
						ai++
					}
				}
			}
		} else {
			// min_v < cur_thresh: at least one edit budget remains; expand all child edges.
			mut c_idx := node.first_child
			for c_idx >= 0 {
				push_edge_transition(t, c_idx, frame.depth, frame.col, frame.min_v, q_syms,
					k, cur_thresh, mut stack)
				c_idx = t.nodes[c_idx].next_sibling
			}
		}
	}

	return build_automaton_result(d, mut heap, states_visited, total_matched, truncated,
		cur_thresh, rev)
}

@[inline]
fn push_edge_transition(t &TrieData, child_idx int, start_depth int, start_col u64, start_min_v u8, q_syms []u32, k int, cur_thresh int, mut stack []TrieDfsFrame) {
	cn := t.nodes[child_idx]
	e_off := cn.edge_off
	e_len := cn.edge_len
	m := q_syms.len
	// Leaf length lower bound: if this node has no children, total word length is fixed!
	if cn.first_child < 0 && abs_diff_int(m, start_depth + e_len) > cur_thresh {
		return
	}
	w := 2 * k + 1
	lim := u8(k + 1)

	mut c0 := col_get(start_col, 0)
	mut c1 := col_get(start_col, 1)
	mut c2 := col_get(start_col, 2)
	mut c3 := col_get(start_col, 3)
	mut c4 := col_get(start_col, 4)

	mut depth := start_depth
	mut min_v := start_min_v
	mut pos := 0

	// Immediate single-active-entry exact suffix check BEFORE stepping DP!
	if int(min_v) == cur_thresh {
		mut active_j := -1
		mut active_cnt := 0
		if int(c0) <= cur_thresh {
			active_j = 0
			active_cnt++
		}
		if w > 1 && int(c1) <= cur_thresh {
			active_j = 1
			active_cnt++
		}
		if w > 2 && int(c2) <= cur_thresh {
			active_j = 2
			active_cnt++
		}
		if w > 3 && int(c3) <= cur_thresh {
			active_j = 3
			active_cnt++
		}
		if w > 4 && int(c4) <= cur_thresh {
			active_j = 4
			active_cnt++
		}
		if active_cnt == 1 {
			qi := depth - k + active_j
			if qi < 0 || qi + e_len > m {
				return
			}
			for r in 0 .. e_len {
				if t.edge_syms[e_off + r] != q_syms[qi + r] {
					return
				}
			}
			stack << TrieDfsFrame{
				node_idx: child_idx
				depth:    depth + e_len
				col:      start_col
				min_v:    min_v
			}
			return
		}
	}

	for pos < e_len {
		sym := t.edge_syms[e_off + pos]
		p1 := depth + 1
		mut n0 := lim
		mut n1 := lim
		mut n2 := lim
		mut n3 := lim
		mut n4 := lim
		min_v = lim

		// j = 0
		i0 := p1 - k
		if i0 == 0 {
			n0 = if p1 > k { lim } else { u8(p1) }
		} else if i0 > 0 && i0 <= m {
			mut best := c0 + if q_syms[i0 - 1] == sym { u8(0) } else { u8(1) }
			if w > 1 {
				del := c1 + u8(1)
				if del < best {
					best = del
				}
			}
			n0 = if best > lim { lim } else { best }
		}
		if n0 < min_v {
			min_v = n0
		}

		// j = 1
		if w > 1 {
			i1 := p1 - k + 1
			if i1 == 0 {
				n1 = if p1 > k { lim } else { u8(p1) }
			} else if i1 > 0 && i1 <= m {
				mut best := c1 + if q_syms[i1 - 1] == sym { u8(0) } else { u8(1) }
				if w > 2 {
					del := c2 + u8(1)
					if del < best {
						best = del
					}
				}
				ins := n0 + u8(1)
				if ins < best {
					best = ins
				}
				n1 = if best > lim { lim } else { best }
			}
			if n1 < min_v {
				min_v = n1
			}
		}

		// j = 2
		if w > 2 {
			i2 := p1 - k + 2
			if i2 == 0 {
				n2 = if p1 > k { lim } else { u8(p1) }
			} else if i2 > 0 && i2 <= m {
				mut best := c2 + if q_syms[i2 - 1] == sym { u8(0) } else { u8(1) }
				if w > 3 {
					del := c3 + u8(1)
					if del < best {
						best = del
					}
				}
				ins := n1 + u8(1)
				if ins < best {
					best = ins
				}
				n2 = if best > lim { lim } else { best }
			}
			if n2 < min_v {
				min_v = n2
			}
		}

		// j = 3
		if w > 3 {
			i3 := p1 - k + 3
			if i3 == 0 {
				n3 = if p1 > k { lim } else { u8(p1) }
			} else if i3 > 0 && i3 <= m {
				mut best := c3 + if q_syms[i3 - 1] == sym { u8(0) } else { u8(1) }
				if w > 4 {
					del := c4 + u8(1)
					if del < best {
						best = del
					}
				}
				ins := n2 + u8(1)
				if ins < best {
					best = ins
				}
				n3 = if best > lim { lim } else { best }
			}
			if n3 < min_v {
				min_v = n3
			}
		}

		// j = 4
		if w > 4 {
			i4 := p1 - k + 4
			if i4 == 0 {
				n4 = if p1 > k { lim } else { u8(p1) }
			} else if i4 > 0 && i4 <= m {
				mut best := c4 + if q_syms[i4 - 1] == sym { u8(0) } else { u8(1) }
				ins := n3 + u8(1)
				if ins < best {
					best = ins
				}
				n4 = if best > lim { lim } else { best }
			}
			if n4 < min_v {
				min_v = n4
			}
		}

		c0 = n0
		c1 = n1
		c2 = n2
		c3 = n3
		c4 = n4
		depth = p1
		pos++

		if int(min_v) > cur_thresh {
			return
		}
		// Single-active-entry exact suffix shortcut along the rest of this compressed edge!
		if pos < e_len && int(min_v) == cur_thresh {
			mut active_j := -1
			mut active_cnt := 0
			if int(c0) <= cur_thresh {
				active_j = 0
				active_cnt++
			}
			if w > 1 && int(c1) <= cur_thresh {
				active_j = 1
				active_cnt++
			}
			if w > 2 && int(c2) <= cur_thresh {
				active_j = 2
				active_cnt++
			}
			if w > 3 && int(c3) <= cur_thresh {
				active_j = 3
				active_cnt++
			}
			if w > 4 && int(c4) <= cur_thresh {
				active_j = 4
				active_cnt++
			}
			if active_cnt == 1 {
				rem := e_len - pos
				qi := depth - k + active_j
				if qi < 0 || qi + rem > m {
					return
				}
				for r in 0 .. rem {
					if t.edge_syms[e_off + pos + r] != q_syms[qi + r] {
						return
					}
				}
				depth += rem
				break
			}
		}
	}
	packed := u64(c0) | (u64(c1) << 8) | (u64(c2) << 16) | (u64(c3) << 24) | (u64(c4) << 32)
	stack << TrieDfsFrame{
		node_idx: child_idx
		depth:    depth
		col:      packed
		min_v:    min_v
	}
}

// TrieIndex is a thread-safe, ref-counted exact Levenshtein automaton (k <= 2) backed by a
// path-compressed u32 symbol trie over .bytes, .codepoints, or .graphemes.
pub struct TrieIndex {
mut:
	state       &TrieState = unsafe { nil }
	initialized bool
}

// new_trie_index validates cfg and constructs an empty fuzzy.TrieIndex.
pub fn new_trie_index(cfg IndexConfig) !TrieIndex {
	cfg.validate()!
	data := init_fuzzy_data(cfg)!
	az_fp := data.az.fingerprint()
	mtx := sync.new_mutex()
	st := &TrieState{
		base: FuzzyState{
			mtx:    mtx
			refs:   1
			closed: false
			rev:    1
			az_fp:  az_fp
			data:   data
		}
		trie: init_trie_data()
	}
	return TrieIndex{
		state:       st
		initialized: true
	}
}

// clone_handle acquires an additional ref-counted handle for safe cross-thread sharing.
pub fn (idx &TrieIndex) clone_handle() !TrieIndex {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'trie index is uninitialized')
	}
	mut st := idx.state
	st.base.mtx.lock()
	if st.base.closed {
		st.base.mtx.unlock()
		return errors.new_literal(err_closed, .closed, 'trie index is closed')
	}
	_ = stdatomic.add_i64(&st.base.refs, 1)
	st.base.mtx.unlock()
	return TrieIndex{
		state:       st
		initialized: true
	}
}

// is_valid reports whether idx is initialized and not destroyed.
pub fn (idx &TrieIndex) is_valid() bool {
	return idx.initialized && idx.state != unsafe { nil }
}

// unit_kind returns the fixed edit-distance UnitKind (.unset if uninitialized).
pub fn (idx &TrieIndex) unit_kind() UnitKind {
	if !idx.initialized || idx.state == unsafe { nil } {
		return .unset
	}
	mut st := idx.state
	st.base.mtx.lock()
	defer {
		st.base.mtx.unlock()
	}
	return st.base.data.unit
}

// unicode_profile returns the pinned UnicodeProfile (.unset if uninitialized).
pub fn (idx &TrieIndex) unicode_profile() ctext.UnicodeProfile {
	if !idx.initialized || idx.state == unsafe { nil } {
		return .unset
	}
	mut st := idx.state
	st.base.mtx.lock()
	defer {
		st.base.mtx.unlock()
	}
	return st.base.data.profile
}

// analyzer_fingerprint returns the canonical u64 fingerprint of the index's Analyzer.
pub fn (idx &TrieIndex) analyzer_fingerprint() u64 {
	if !idx.initialized || idx.state == unsafe { nil } {
		return 0
	}
	return idx.state.base.az_fp
}

fn (mut st TrieState) add_or_upsert_locked(term_id TermId, raw_term string, is_upsert bool) ! {
	if st.base.closed {
		return errors.new_literal(err_closed, .closed, 'trie index is closed')
	}
	// Measure exact post-normalization symbol count (handles Unicode NFD/NFKC expansion).
	ulen := preview_analyzed_unit_len(&st.base.data, raw_term)!
	// Worst-case trie growth for one inserted term: 2 nodes (split + leaf) + ulen symbols.
	est_extra := u64(96) + u64(ulen) * u64(4)
	existed := st.base.data.id_map.contains(u64(term_id))
	old_slot := if existed { st.base.data.id_map.get(u64(term_id)) or { -1 } } else { -1 }

	slot_idx := add_or_upsert_slot_locked(mut st.base, term_id, raw_term, is_upsert, est_extra) or {
		// If grapheme cluster compaction ran before rejection, resync trie to the new cluster IDs!
		if st.trie.cluster_epoch != st.base.data.cluster_epoch {
			st.trie.rebuild_from_data(&st.base.data)
			sync_aux_bytes_locked(mut st.base.data, st.trie.footprint_bytes()) or {
				errors.destroy_error(err)
			}
		}
		return err
	}

	if st.trie.cluster_epoch != st.base.data.cluster_epoch {
		st.trie.rebuild_from_data(&st.base.data)
	} else {
		if old_slot >= 0 {
			st.trie.remove_slot(old_slot)
		}
		mut syms := []u32{cap: st.base.data.slots[slot_idx].unit_len}
		unsafe { syms.flags.set(.noslices) }
		extract_slot_syms_into(&st.base.data, slot_idx, mut syms)
		st.trie.insert_slot(slot_idx, syms)
		unsafe { syms.free() }
		if st.trie.dead_edge_u32 >= 4096 && st.trie.dead_edge_u32 > st.trie.live_edge_u32 {
			st.trie.rebuild_from_data(&st.base.data)
		}
	}
	sync_aux_bytes_locked(mut st.base.data, st.trie.footprint_bytes())!
}

// add strictly inserts (term_id, raw_term), failing atomically on duplicate term_id.
pub fn (mut idx TrieIndex) add(term_id TermId, raw_term string) ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'trie index is uninitialized')
	}
	if term_id == 0 {
		return errors.new_literal(err_invalid_term_id, .invalid_input, 'term_id must be non-zero')
	}
	mut st := idx.state
	st.base.mtx.lock()
	defer {
		st.base.mtx.unlock()
	}
	st.add_or_upsert_locked(term_id, raw_term, false)!
}

// upsert inserts or atomically replaces term_id, preserving previous state on error.
pub fn (mut idx TrieIndex) upsert(term_id TermId, raw_term string) ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'trie index is uninitialized')
	}
	if term_id == 0 {
		return errors.new_literal(err_invalid_term_id, .invalid_input, 'term_id must be non-zero')
	}
	mut st := idx.state
	st.base.mtx.lock()
	defer {
		st.base.mtx.unlock()
	}
	st.add_or_upsert_locked(term_id, raw_term, true)!
}

// remove deletes term_id from the trie vocabulary, returning RemoveResult{ removed: true } if present.
pub fn (mut idx TrieIndex) remove(term_id TermId) !RemoveResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'trie index is uninitialized')
	}
	if term_id == 0 {
		return errors.new_literal(err_invalid_term_id, .invalid_input, 'term_id must be non-zero')
	}
	mut st := idx.state
	st.base.mtx.lock()
	defer {
		st.base.mtx.unlock()
	}
	removed_slot := remove_slot_locked(mut st.base, term_id)!
	if removed_slot < 0 {
		return RemoveResult{
			removed: false
		}
	}
	if st.base.data.live_term_count == 0 || st.trie.cluster_epoch != st.base.data.cluster_epoch {
		st.trie.rebuild_from_data(&st.base.data)
	} else {
		st.trie.remove_slot(removed_slot)
		if st.trie.dead_edge_u32 >= 4096 && st.trie.dead_edge_u32 > st.trie.live_edge_u32 {
			st.trie.rebuild_from_data(&st.base.data)
		}
	}
	sync_aux_bytes_locked(mut st.base.data, st.trie.footprint_bytes()) or {
		errors.destroy_error(err)
	}
	return RemoveResult{
		removed: true
	}
}

// contains reports whether term_id is currently indexed.
pub fn (idx &TrieIndex) contains(term_id TermId) bool {
	if !idx.initialized || idx.state == unsafe { nil } || term_id == 0 {
		return false
	}
	mut st := idx.state
	st.base.mtx.lock()
	defer {
		st.base.mtx.unlock()
	}
	return st.base.data.id_map.contains(u64(term_id))
}

// term_count returns the number of live indexed terms.
pub fn (idx &TrieIndex) term_count() int {
	if !idx.initialized || idx.state == unsafe { nil } {
		return 0
	}
	mut st := idx.state
	st.base.mtx.lock()
	defer {
		st.base.mtx.unlock()
	}
	return st.base.data.live_term_count
}

// stats returns descriptive index counts, unit kind, revision, and memory usage.
pub fn (idx &TrieIndex) stats() IndexStats {
	if !idx.initialized || idx.state == unsafe { nil } {
		return IndexStats{}
	}
	mut st := idx.state
	st.base.mtx.lock()
	defer {
		st.base.mtx.unlock()
	}
	d := &st.base.data
	return IndexStats{
		term_count:         d.live_term_count
		unit_kind:          d.unit
		unicode_profile:    d.profile
		revision:           st.base.rev
		memory_used_bytes:  d.budget.used()
		memory_limit_bytes: d.memory_budget_bytes
	}
}

// search executes an exact Levenshtein automaton (k <= 2) traversal intersected with the
// compressed u32 symbol trie. Sets is_truncated() == true iff max_states is reached.
pub fn (idx &TrieIndex) search(ctx &bctx.Context, raw_query string, opts AutomatonSearchOptions) !AutomatonSearchResult {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'trie index is uninitialized')
	}
	opts.validate()!
	check_ctx(ctx)!
	_ = ctext.view(raw_query) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid UTF-8 in fuzzy query')
	}
	if raw_query == '' {
		return errors.new_literal(err_invalid_query, .invalid_input, 'fuzzy query must not be empty')
	}
	mut st := idx.state
	st.base.mtx.lock()
	defer {
		st.base.mtx.unlock()
	}
	if st.base.closed {
		return errors.new_literal(err_closed, .closed, 'trie index is closed')
	}
	d := &st.base.data
	mut ts := d.az.analyze(raw_query) or { return map_analyzer_err(err) }
	defer {
		ts.destroy()
	}
	if ts.len() == 0 {
		return AutomatonSearchResult{
			hits:           []SearchHit{}
			spans:          []HitSpan{}
			term_buf:       []u8{}
			states_visited: 0
			total_matched:  0
			truncated:      false
			final_thr:      opts.max_distance
			rev:            st.base.rev
			initialized:    true
		}
	}
	if ts.len() > 1 {
		return errors.new_literal(err_invalid_query, .invalid_input, 'fuzzy query must analyze to a single token')
	}
	q_bytes := ts.term_bytes(0) or { return map_analyzer_err(err) }
	if q_bytes.len == 0 {
		return AutomatonSearchResult{
			hits:           []SearchHit{}
			spans:          []HitSpan{}
			term_buf:       []u8{}
			states_visited: 0
			total_matched:  0
			truncated:      false
			final_thr:      opts.max_distance
			rev:            st.base.rev
			initialized:    true
		}
	}
	mut q_syms := []u32{cap: q_bytes.len}
	unsafe { q_syms.flags.set(.noslices) }
	defer {
		unsafe { q_syms.free() }
	}
	match d.unit {
		.bytes {
			for b in q_bytes {
				q_syms << u32(b)
			}
		}
		.codepoints {
			encode_query_codepoints(q_bytes, mut q_syms)!
		}
		.graphemes {
			encode_query_graphemes(d, q_bytes, mut q_syms)!
		}
		.unset {
			return errors.new_literal(err_invalid_config, .invalid_input, 'fuzzy unit kind is unset')
		}
	}
	return search_trie_locked(d, &st.trie, ctx, q_syms, opts, st.base.rev)
}

// close marks the shared index state closed across all cloned handles; idempotent.
pub fn (mut idx TrieIndex) close() ! {
	if !idx.initialized || idx.state == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'trie index is uninitialized')
	}
	mut st := idx.state
	st.base.mtx.lock()
	st.base.closed = true
	st.base.mtx.unlock()
}

// destroy releases this handle's reference and underlying state on final release.
pub fn (mut idx TrieIndex) destroy() {
	if !idx.initialized || idx.state == unsafe { nil } {
		return
	}
	mut st := idx.state
	idx.state = unsafe { nil }
	idx.initialized = false
	rem := stdatomic.sub_i64(&st.base.refs, 1)
	if rem != 0 {
		return
	}
	free_trie_data(mut st.trie)
	free_fuzzy_data(mut st.base.data)
	st.base.mtx.destroy()
	unsafe {
		free(st.base.mtx)
		free(st)
	}
}
