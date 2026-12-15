Module {
	name: 'search'
	description: 'Explicit-policy full-text, fuzzy, and vector retrieval library for V: versioned Unicode 16.0.0/18.0.0 text analyzer, inverted index with Roaring bitmap postings, boolean/phrase queries with galloping positional skips, BM25 ranking, and shadow-index migration contract; exact top-k fuzzy scanning over bytes/codepoints/graphemes; exact and HNSW nearest-neighbor vector search; Product Quantization (PQ/ADC); and hybrid RRF/weighted fusion with storage-backed snapshots'
	version: '0.2.0'
	license: 'MIT'
	author: 'Lukasz Radkiewicz'
	repo_url: 'https://github.com/radoxv/search'
	repo_branch: 'main'
	dependencies: [
		'https://github.com/radoxv/base',
		'https://github.com/radoxv/memory',
		'https://github.com/radoxv/kernels',
		'https://github.com/radoxv/codec',
		'https://github.com/radoxv/collections',
		'https://github.com/radoxv/tasks',
		'https://github.com/radoxv/storage',
	]
}
