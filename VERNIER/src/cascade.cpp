#include "cascade.h"
#include "basis.h"
#include <iostream>
#include <numeric>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <string>
#include <random>
#include <chrono>
#include <omp.h>

using namespace cascade;

// ---------------------------------------------------------------------------
// Build
// ---------------------------------------------------------------------------

static void gram_schmidt(std::vector<double>& W, int d, int r)
{
	// W is column major, d x r.
	for (int c = 0; c < r; ++c)
	{
		double* wc = &W[(size_t)c * d];
		for (int pass = 0; pass < 2; ++pass)
		{
			for (int p = 0; p < c; ++p)
			{
				const double* wp = &W[(size_t)p * d];
				double dot = 0.0;
				for (int i = 0; i < d; ++i) dot += wc[i] * wp[i];
				for (int i = 0; i < d; ++i) wc[i] -= dot * wp[i];
			}
		}
		double nrm = 0.0;
		for (int i = 0; i < d; ++i) nrm += wc[i] * wc[i];
		nrm = std::sqrt(std::max(nrm, 1e-300));
		for (int i = 0; i < d; ++i) wc[i] /= nrm;
	}
}

void CascadeIndex::build_basis(Preprocess& prep, int iters, int sample)
{
	const int d = dim;
	const int m = std::min(N, sample);
	std::vector<int> idx(m);
	std::mt19937 rng(12345u);
	for (int i = 0; i < m; ++i) idx[i] = (int)(rng() % (unsigned)N);

	// Column-major V (d x r), random start.
	std::vector<double> V((size_t)d * r);
	std::normal_distribution<double> gauss(0.0, 1.0);
	for (size_t i = 0; i < V.size(); ++i) V[i] = gauss(rng);
	gram_schmidt(V, d, r);

	std::vector<double> A((size_t)m * r);
	const int nthreads = omp_get_max_threads();
	std::vector<std::vector<double>> Wt(nthreads, std::vector<double>((size_t)d * r));

	const bool random_subspace = (std::getenv("CAS_SUB") != NULL
		&& std::string(std::getenv("CAS_SUB")) == "rand");

	for (int it = 0; it < iters; ++it)
	{
		if (random_subspace) break;
		// A = S V  (m x r), then W = S^T A  (d x r).
		#pragma omp parallel for schedule(static)
		for (int s = 0; s < m; ++s)
		{
			const float* x = data[idx[s]];
			double* a = &A[(size_t)s * r];
			for (int c = 0; c < r; ++c)
			{
				const double* vc = &V[(size_t)c * d];
				double acc = 0.0;
				for (int i = 0; i < d; ++i) acc += vc[i] * (double)x[i];
				a[c] = acc;
			}
		}

		#pragma omp parallel
		{
			const int tid = omp_get_thread_num();
			double* W = Wt[tid].data();
			std::fill(W, W + (size_t)d * r, 0.0);
			#pragma omp for schedule(static)
			for (int s = 0; s < m; ++s)
			{
				const float* x = data[idx[s]];
				const double* a = &A[(size_t)s * r];
				for (int c = 0; c < r; ++c)
				{
					const double ac = a[c];
					if (ac == 0.0) continue;
					double* wc = W + (size_t)c * d;
					for (int i = 0; i < d; ++i) wc[i] += ac * (double)x[i];
				}
			}
		}

		std::fill(V.begin(), V.end(), 0.0);
		for (int t = 0; t < nthreads; ++t)
		{
			const double* W = Wt[t].data();
			for (size_t i = 0; i < V.size(); ++i) V[i] += W[i];
		}
		gram_schmidt(V, d, r);
		std::cout << "  power iter " << (it + 1) << "/" << iters << std::flush;
		if (it + 1 == iters) std::cout << std::endl;
	}

	// P is r x d row major: row c is the c-th basis vector.
	P.resize((size_t)r * d);
	for (int c = 0; c < r; ++c)
		for (int i = 0; i < d; ++i)
			P[(size_t)c * d + i] = (float)V[(size_t)c * d + i];
}

void CascadeIndex::project_all(Preprocess& prep)
{
	const int d = dim;
	rho.resize(N);
	nrm.resize(N);
	pid.resize(N);

	std::vector<float> nrm_orig(N);
	std::vector<double> rho_orig(N);
	std::vector<float> Y_orig((size_t)N * r);

	#pragma omp parallel for schedule(static)
	for (int i = 0; i < N; ++i)
	{
		const float* x = data[i];
		float* y = &Y_orig[(size_t)i * r];
		double yn2 = 0.0;
		for (int c = 0; c < r; ++c)
		{
			const float* pc = &P[(size_t)c * d];
			double acc = 0.0;
			for (int j = 0; j < d; ++j) acc += (double)pc[j] * (double)x[j];
			y[c] = (float)acc;
			yn2 += acc * acc;
		}
		const double sq = (double)prep.SquareLen[i];
		// Inflate the residual so that the interval stays certified under the
		// float32 rounding of y.  The slack is O(1e-6) relative.
		double rr = std::sqrt(std::max(sq - yn2, 0.0));
		rr += 1e-6 * std::sqrt(std::max(sq, 0.0)) + 1e-9;
		rho_orig[i] = rr;
		nrm_orig[i] = (float)std::sqrt(std::max(sq, 0.0));
	}

	// Sort by decreasing norm and store the projected data contiguously.
	std::vector<int> ord(N);
	std::iota(ord.begin(), ord.end(), 0);
	std::sort(ord.begin(), ord.end(), [&](int a, int b) {
		if (nrm_orig[a] != nrm_orig[b]) return nrm_orig[a] > nrm_orig[b];
		return a < b;
	});

	// Transpose into r x N so that a query evaluates a block of intervals with
	// unit-stride vector accumulations.
	Yt.assign((size_t)r * N, 0.0f);
	#pragma omp parallel for schedule(static)
	for (int jb = 0; jb < N; jb += 64)
	{
		const int je = std::min(N, jb + 64);
		for (int c = 0; c < r; ++c)
		{
			float* dst = &Yt[(size_t)c * N + jb];
			for (int j = jb; j < je; ++j)
				dst[j - jb] = Y_orig[(size_t)ord[j] * r + c];
		}
	}

	#pragma omp parallel for schedule(static)
	for (int j = 0; j < N; ++j)
	{
		const int i = ord[j];
		rho[j] = (float)rho_orig[i];
		nrm[j] = nrm_orig[i];
		pid[j] = i;
	}
	pos_of_id.assign(N, -1);
	for (int j = 0; j < N; ++j)
		pos_of_id[pid[j]] = j;

	// Keep the raw vectors in scan order as well.  Verifications then read a
	// contiguous run of the norm order instead of jumping through the original
	// row order, which is the dominant cost of an exact cascade at large d.
	flat.resize((size_t)N * dim);
	#pragma omp parallel for schedule(static)
	for (int j = 0; j < N; ++j)
		std::memcpy(&flat[(size_t)j * dim], data[ord[j]], (size_t)dim * sizeof(float));

	std::vector<float>().swap(Y_orig);
}

	// Quantize the sorted profile into b-bit codes with per-entry min/max.
	// Each reconstruction satisfies |v - v_hat| <= step/2; the query adds
	// sum_c |z_c| step_c/2 + q_perp step_rho/2 to the interval radius.
	auto quantize_vec = [](const float* src, long long n, int bits,
		float& vmin, float& vstep, std::vector<uint8_t>& q8,
		std::vector<uint16_t>& q16)
	{
		double mn = src[0], mx = src[0];
		for (long long i = 1; i < n; ++i) {
			const double v = src[i];
			if (v < mn) mn = v;
			if (v > mx) mx = v;
		}
		const int maxcode = (1 << bits) - 1;
		const double step = (mx > mn) ? (mx - mn) / maxcode : 0.0;
		vmin = (float)mn;
		vstep = (float)step;
		if (bits <= 8) {
			const size_t bytes = (bits == 4)
				? (size_t)((n + 1) / 2) : (size_t)n;
			q8.assign(bytes, 0);
			for (long long i = 0; i < n; ++i) {
				int code;
				if (step > 0.0) {
					double t = ((double)src[i] - mn) / step;
					code = (int)std::llround(t);
				}
				else code = 0;
				if (code < 0) code = 0;
				if (code > maxcode) code = maxcode;
				if (bits == 4) {
					const size_t k = (size_t)i;
					if ((k & 1) == 0) q8[k >> 1] = (uint8_t)(q8[k >> 1] | (uint8_t)code);
					else q8[k >> 1] = (uint8_t)(q8[k >> 1] | (uint8_t)(code << 4));
				}
				else q8[i] = (uint8_t)code;
			}
		}
		else {
			q16.resize((size_t)n);
			for (long long i = 0; i < n; ++i) {
				int code;
				if (step > 0.0) {
					double t = ((double)src[i] - mn) / step;
					code = (int)std::llround(t);
				}
				else code = 0;
				if (code < 0) code = 0;
				if (code > maxcode) code = maxcode;
				q16[i] = (uint16_t)code;
			}
		}
	};

void CascadeIndex::quantize_profiles()
{
	ymin.resize(r);
	ystep.resize(r);
	// Yt is r x N column-major, so each coordinate is a contiguous column.
	Yq8.clear(); Yq16.clear();
	if (qbits == 4)
		Yq8.assign(((size_t)r * N + 1) / 2, 0);
	for (int c = 0; c < r; ++c) {
		const float* col = &Yt[(size_t)c * N];
		if (qbits == 4) {
			const size_t kbase = (size_t)c * N;
			double mn = col[0], mx = col[0];
			for (int i = 1; i < N; ++i) {
				const double v = col[i];
				if (v < mn) mn = v;
				if (v > mx) mx = v;
			}
			const double step = (mx > mn) ? (mx - mn) / 15.0 : 0.0;
			ymin[c] = (float)mn;
			ystep[c] = (float)step;
			for (int i = 0; i < N; ++i) {
				int code = step > 0.0
					? (int)std::llround(((double)col[i] - mn) / step) : 0;
				if (code < 0) code = 0;
				if (code > 15) code = 15;
				const size_t k = kbase + (size_t)i;
				if ((k & 1) == 0)
					Yq8[k >> 1] = (uint8_t)(Yq8[k >> 1] | (uint8_t)code);
				else
					Yq8[k >> 1] = (uint8_t)(Yq8[k >> 1] | (uint8_t)(code << 4));
			}
		}
		else if (qbits == 8) {
			if (Yq8.size() != (size_t)r * N) Yq8.assign((size_t)r * N, 0);
			float mn, st;
			std::vector<uint8_t> tmp;
			quantize_vec(col, N, 8, mn, st, tmp, Yq16);
			ymin[c] = mn; ystep[c] = st;
			std::memcpy(&Yq8[(size_t)c * N], tmp.data(), (size_t)N);
		}
		else {
			float mn, st;
			std::vector<uint16_t> tmp;
			quantize_vec(col, N, 16, mn, st, Yq8, tmp);
			ymin[c] = mn; ystep[c] = st;
			if (Yq16.size() != (size_t)r * N) Yq16.resize((size_t)r * N);
			std::memcpy(&Yq16[(size_t)c * N], tmp.data(), (size_t)N * sizeof(uint16_t));
		}
	}
	// Residual norms share the same bit width.
	if (qbits == 4) {
		const size_t nb = ((size_t)N + 1) / 2;
		rhoq8.assign(nb, 0);
		double mn = rho[0], mx = rho[0];
		for (int i = 1; i < N; ++i) {
			if ((double)rho[i] < mn) mn = rho[i];
			if ((double)rho[i] > mx) mx = rho[i];
		}
		const double step = (mx > mn) ? (mx - mn) / 15.0 : 0.0;
		rhomin = (float)mn; rhostep = (float)step;
		for (int i = 0; i < N; ++i) {
			int code = step > 0.0
				? (int)std::llround(((double)rho[i] - mn) / step) : 0;
			if (code < 0) code = 0;
			if (code > 15) code = 15;
			if ((i & 1) == 0) rhoq8[(size_t)i >> 1] = (uint8_t)(rhoq8[(size_t)i >> 1] | (uint8_t)code);
			else rhoq8[(size_t)i >> 1] = (uint8_t)(rhoq8[(size_t)i >> 1] | (uint8_t)(code << 4));
		}
	}
	else if (qbits == 8) {
		rhoq8.resize(N);
		float mn, st;
		std::vector<uint8_t> tmp;
		quantize_vec(rho.data(), N, 8, mn, st, tmp, rhoq16);
		rhomin = mn; rhostep = st;
		std::memcpy(rhoq8.data(), tmp.data(), (size_t)N);
	}
	else {
		rhoq16.resize(N);
		float mn, st;
		std::vector<uint16_t> tmp;
		quantize_vec(rho.data(), N, 16, mn, st, rhoq8, tmp);
		rhomin = mn; rhostep = st;
		std::memcpy(rhoq16.data(), tmp.data(), (size_t)N * sizeof(uint16_t));
	}
	// The float profile is no longer needed in quantized mode.
	std::vector<float>().swap(Yt);
	std::vector<float>().swap(rho);
}

float CascadeIndex::get_y(int c, int p) const
{
	if (qbits == 0) return Yt[(size_t)c * N + p];
	if (qbits == 4) {
		const size_t k = (size_t)c * N + (size_t)p;
		const uint8_t byte = Yq8[k >> 1];
		const int code = (k & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
		return ymin[c] + ystep[c] * (float)code;
	}
	if (qbits == 8)
		return ymin[c] + ystep[c] * (float)Yq8[(size_t)c * N + p];
	return ymin[c] + ystep[c] * (float)Yq16[(size_t)c * N + p];
}

float CascadeIndex::get_rho(int p) const
{
	if (qbits == 0) return rho[p];
	if (qbits == 4) {
		const uint8_t byte = rhoq8[(size_t)p >> 1];
		const int code = (p & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
		return rhomin + rhostep * (float)code;
	}
	if (qbits == 8)
		return rhomin + rhostep * (float)rhoq8[p];
	return rhomin + rhostep * (float)rhoq16[p];
}

size_t CascadeIndex::profile_bytes() const
{
	if (qbits == 0) return Yt.size() * sizeof(float) + rho.size() * sizeof(float);
	return Yq8.size() + Yq16.size() * sizeof(uint16_t)
		+ rhoq8.size() + rhoq16.size() * sizeof(uint16_t);
}

size_t CascadeIndex::float_profile_bytes() const
{
	return ((size_t)r + 1) * (size_t)N * sizeof(float);
}

CascadeIndex::CascadeIndex(Preprocess& prep, int r_, int block_, int iters, int sample)
	: r(r_), block(block_)
{
	N = prep.data.N;
	dim = prep.data.dim;
	data = prep.data.val;
	if (const char* qb = std::getenv("CAS_QBITS")) {
		const int v = std::atoi(qb);
		if (v == 4 || v == 8 || v == 16) qbits = v;
	}

	std::cout << std::endl << "BUILDING CASCADE INDEX (r=" << r
		<< ", block=" << block << ")..." << std::endl;
	lsh::timer timer;
	build_basis(prep, iters, sample);
	project_all(prep);
	if (qbits > 0) quantize_profiles();
	std::cout << "CASCADE BUILD TIME: " << timer.elapsed() << "s, "
		<< N << "x" << dim << " -> " << N << "x" << r << std::endl << std::endl;
}

// ---------------------------------------------------------------------------
// Query
// ---------------------------------------------------------------------------

static inline float dot_ff(const float* a, const float* b, int d)
{
	// Use the same accumulation order as the NormRank scan and the benchmark
	// oracle, so exact top-k ties are resolved identically.
	return cal_inner_product(const_cast<float*>(a), const_cast<float*>(b), d);
}

struct GateItem
{
	float U;
	int pos;
};
struct GateCmp
{
	bool operator()(const GateItem& a, const GateItem& b) const { return a.U < b.U; }
};

void CascadeQuery::search(CascadeIndex& index, Preprocess& prep)
{
	lsh::timer timer;
	const int d = index.dim;
	const int r = index.r;
	const int N = index.N;
	const int cap = (UB > 0 && UB < k) ? UB : k;
	// c = 1 verifies every object whose interval reaches the threshold (exact).
	// c > 1 is the approximation factor: an unverified object has
	// q.x < c * T, so the returned k-th score satisfies T_k >= T*/c.
	const float scale = (c > 1.0f) ? c : 1.0f;

	float* qp = query_point;
	float qn = 0.0f;
	for (int i = 0; i < d; ++i) qn += qp[i] * qp[i];
	qn = std::sqrt(qn);

	// z = P q and q_perp.
	std::vector<double> z(r, 0.0);
	double zn2 = 0.0;
	for (int c = 0; c < r; ++c)
	{
		const float* pc = &index.P[(size_t)c * d];
		double acc = 0.0;
		for (int i = 0; i < d; ++i) acc += (double)pc[i] * (double)qp[i];
		z[c] = acc;
		zn2 += acc * acc;
	}
	const double qper = std::sqrt(std::max((double)qn * qn - zn2, 0.0));
	const float qn_safe = qn * (1.0f + 1e-6f) + 1e-9f;
	std::vector<float> zf(r);
	for (int c = 0; c < r; ++c) zf[c] = (float)z[c];
	const float qperf = (float)qper;
	// Certified quantization slack: |y_c - yhat_c| <= step_c/2 and
	// |rho - rhohat| <= rhostep/2 for every stored code.
	double qslack_d = 0.0;
	if (index.qbits > 0) {
		for (int c = 0; c < r; ++c)
			qslack_d += std::fabs((double)zf[c]) * (0.5 * (double)index.ystep[c]);
		qslack_d += qper * (0.5 * (double)index.rhostep);
	}
	const float qslack = (float)qslack_d;

	std::priority_queue<mf_alsh::Res> heap;
	int heap_size = 0;
	float T = -FLT_MAX;

	// Audit warm start: the caller supplies k exact-scored candidates (for
	// example the output of an approximate retriever or a ground-truth list).
	// Those scores are reused, their positions are masked out of the interval
	// frontier because they are already resolved, and the exact scan completes
	// and, if needed, repairs the list.  New inner products are counted in
	// candidates_examined, so an audit run reports only its incremental work.
	std::vector<int> warm_pos;
	if (warm_init != nullptr && !warm_init->empty())
	{
		for (size_t wi = 0; wi < warm_init->size() && (int)wi < cap; ++wi)
		{
			const mf_alsh::Res& r = (*warm_init)[wi];
			heap.push(r);
			heap_size++;
			const int p = (r.id >= 0 && r.id < (int)index.pos_of_id.size())
				? index.pos_of_id[r.id] : -1;
			if (p >= 0) warm_pos.push_back(p);
		}
		std::sort(warm_pos.begin(), warm_pos.end());
		warm_pos.erase(std::unique(warm_pos.begin(), warm_pos.end()), warm_pos.end());
		if (heap_size == cap) T = heap.top().inp;
	}

	// A block of evaluated intervals is one item of the read frontier.  Keeping
	// one item per block (instead of one per object) keeps the priority queue at
	// O(P/B) entries; each block is rescanned for its next maximum only when one
	// of its objects is verified.  The order in which objects are verified is
	// the same decreasing-U order as the per-object gate, so the verification
	// count of Theorem 4.5 is unchanged.
	struct BlockState
	{
		int start;      // first position in the norm order
		int len;
		size_t off;     // offset of this block's interval array
		int argmax;     // index inside the block of the current maximum
	};
	struct BlockItem
	{
		float U;
		int id;
	};
	struct BlockCmp
	{
		bool operator()(const BlockItem& a, const BlockItem& b) const
		{
			return a.U < b.U;
		}
	};
	std::priority_queue<BlockItem, std::vector<BlockItem>, BlockCmp> blocks;
	std::vector<BlockState> block_state;
	std::vector<float> uall;
	uall.reserve(1 << 16);
	int next = 0;
	points_scanned = 0;
	blocks_scanned = 0;
	candidates_examined = 0;
	long long n_rescan = 0, n_verify = 0, n_expand = 0;
	double t_expand = 0, t_verify = 0, t_rescan = 0;
	auto now = []() {
		return std::chrono::duration<double>(
			std::chrono::high_resolution_clock::now().time_since_epoch()).count();
	};
	const bool stats = (std::getenv("CAS_STATS") != NULL);
	const bool norm_order = (std::getenv("CAS_ORDER") != NULL
		&& std::string(std::getenv("CAS_ORDER")) == "norm");

	while (true)
	{
		// No unread object can have an upper bound above the threshold, and no
		// already-evaluated block can either: then and only then may we stop.
		float pending = (next < N) ? qn_safe * index.nrm[next] : -FLT_MAX;
		float backlog = blocks.empty() ? -FLT_MAX : blocks.top().U;
		if (heap_size == cap && std::max(pending, backlog) < T * scale) break;

		// Frontier-best-first: expand the unread frontier when its norm bound
		// dominates the largest evaluated interval.  Verifying an object with a
		// smaller endpoint while an unread object has a larger one would spend
		// an inner product out of upper-bound order and forfeit the exact
		// frontier count of Theorem 4.5.  CAS_ORDER=norm forces a full norm
		// prefix scan and is the ablation arm.
		if (next < N && (pending >= backlog
			|| (norm_order && pending >= T * scale)))
		{
			const double t0 = stats ? now() : 0.0;
			const int end = std::min(N, next + index.block);
			const int len = end - next;
			const size_t off = uall.size();
			uall.resize(off + len);
			float* ubuf = uall.data() + off;
			// ubuf = q_perp rho + slack, then add z.y column by column.
			for (int j = 0; j < len; ++j) {
				const int p = next + j;
				ubuf[j] = qperf * index.get_rho(p) + qslack
					+ 1e-5f * qn_safe * index.nrm[p] + 1e-6f;
			}
			for (int c = 0; c < r; ++c) {
				const float zc = zf[c];
				if (index.qbits == 0) {
					const float* col = &index.Yt[(size_t)c * N + next];
					for (int j = 0; j < len; ++j) ubuf[j] += zc * col[j];
				}
				else if (index.qbits == 8) {
					const uint8_t* col = &index.Yq8[(size_t)c * N + next];
					const float mn = index.ymin[c], st = index.ystep[c];
					for (int j = 0; j < len; ++j)
						ubuf[j] += zc * (mn + st * (float)col[j]);
				}
				else if (index.qbits == 16) {
					const uint16_t* col = &index.Yq16[(size_t)c * N + next];
					const float mn = index.ymin[c], st = index.ystep[c];
					for (int j = 0; j < len; ++j)
						ubuf[j] += zc * (mn + st * (float)col[j]);
				}
				else {
					const size_t kbase = (size_t)c * N + (size_t)next;
					const uint8_t* packed = &index.Yq8[kbase >> 1];
					const float mn = index.ymin[c], st = index.ystep[c];
					if ((kbase & 1) == 0) {
						int k = 0;
						for (int j = 0; j + 1 < len; j += 2, ++k) {
							const uint8_t byte = packed[k];
							ubuf[j] += zc * (mn + st * (float)(byte & 0xF));
							ubuf[j + 1] += zc * (mn + st * (float)((byte >> 4) & 0xF));
						}
						if (len & 1) {
							const uint8_t byte = packed[k];
							ubuf[len - 1] += zc * (mn + st * (float)(byte & 0xF));
						}
					}
					else {
						int j = 0;
						ubuf[0] += zc * (mn + st * (float)((packed[0] >> 4) & 0xF));
						int k = 0;
						for (j = 1; j + 1 < len; j += 2, ++k) {
							const uint8_t byte = packed[k + 1];
							ubuf[j] += zc * (mn + st * (float)(byte & 0xF));
							ubuf[j + 1] += zc * (mn + st * (float)((byte >> 4) & 0xF));
						}
						if (j < len) {
							const uint8_t byte = packed[k + 1];
							ubuf[j] += zc * (mn + st * (float)(byte & 0xF));
						}
					}
				}
			}
			if (!warm_pos.empty())
			{
				for (int j = 0; j < len; ++j)
				{
					const int p = next + j;
					if (std::binary_search(warm_pos.begin(), warm_pos.end(), p))
						ubuf[j] = -FLT_MAX;
				}
			}
			points_scanned += len;
			n_expand++;
			float mx = -FLT_MAX;
			int am = -1;
			for (int j = 0; j < len; ++j)
			{
				if (heap_size == cap && ubuf[j] < T * scale) continue;
				if (ubuf[j] > mx) { mx = ubuf[j]; am = j; }
			}
			next = end;
			blocks_scanned++;
			if (am >= 0)
			{
				const int bid = (int)block_state.size();
				block_state.push_back(BlockState{ next - len, len, off, am });
				blocks.push(BlockItem{ mx, bid });
			}
			if (stats) t_expand += now() - t0;
			continue;
		}

		BlockItem it = blocks.top();
		blocks.pop();
		if (heap_size == cap && it.U < T * scale) continue;

		BlockState& bs = block_state[it.id];
		const int pos = bs.start + bs.argmax;
		const int id = index.pid[pos];
		const double tv0 = stats ? now() : 0.0;
		float val = dot_ff(qp, &index.flat[(size_t)pos * d], d);
		candidates_examined++;
		n_verify++;

		if (heap_size < cap)
		{
			heap.push(mf_alsh::Res(id, val));
			heap_size++;
			if (heap_size == cap) T = heap.top().inp;
		}
		else if (val > heap.top().inp)
		{
			heap.pop();
			heap.push(mf_alsh::Res(id, val));
			T = heap.top().inp;
		}

		// Remove the verified object and restore the block maximum.
		uall[bs.off + bs.argmax] = -FLT_MAX;
		if (stats) t_verify += now() - tv0;
		if (std::getenv("CAS_NORESCAN")) continue;
		const double tr0 = stats ? now() : 0.0;
		float mx = -FLT_MAX;
		int am = -1;
		for (int j = 0; j < bs.len; ++j)
		{
			const float u = uall[bs.off + j];
			if (u > mx) { mx = u; am = j; }
		}
		n_rescan += bs.len;
		if (stats) t_rescan += now() - tr0;
		if (am >= 0 && (!(heap_size == cap) || mx >= T * scale))
		{
			bs.argmax = am;
			blocks.push(BlockItem{ mx, it.id });
		}
	}

	res.clear();
	res.resize(heap_size);
	int rr = heap_size - 1;
	while (rr >= 0)
	{
		res[rr] = heap.top();
		heap.pop();
		rr--;
	}
	if (stats)
		std::cout << "CSSTATS expand=" << n_expand
			<< " verify=" << n_verify << " rescan=" << n_rescan
			<< " scanned=" << points_scanned
			<< " texp=" << t_expand * 1e3
			<< " tver=" << t_verify * 1e3
			<< " tres=" << t_rescan * 1e3 << std::endl;

	// Profile-geometry diagnostics: the angle of the query to the subspace and
	// the dispersion of the object profile angles on the expanded frontier.
	if (std::getenv("CAS_ANGLE"))
	{
		const double zn = std::sqrt(std::max((double)qn * qn - qper * qper, 0.0));
		stat_beta = (float)(std::atan2(qper, zn) * 180.0 / 3.141592653589793);
		const int stride = std::max(1, next / 2000);
		std::vector<float> alphas;
		double urat = 0.0;
		int cnt = 0;
		for (int p = 0; p < next; p += stride)
		{
			const double nh = index.nrm[p];
			const double rh = index.get_rho(p);
			const double yh = std::sqrt(std::max(nh * nh - rh * rh, 0.0));
			alphas.push_back((float)(std::atan2(rh, yh) * 180.0 / 3.141592653589793));
			if (uall[p] > -FLT_MAX * 0.5f) {
				urat += (double)uall[p] / std::max(qn_safe * nh, 1e-12);
				cnt++;
			}
		}
		if (!alphas.empty())
		{
			std::sort(alphas.begin(), alphas.end());
			stat_alpha = alphas[alphas.size() / 2];
		}
		else stat_alpha = 0.0f;

		// Validation of the verification-optimal count on a few queries: the
		// exact number of objects (over the whole collection) whose certified
		// interval reaches the final threshold.  It must equal G when c=1.
		if (std::getenv("CAS_IDEAL") && flag < 3 && c <= 1.0f
			&& index.qbits == 0)
		{
			long long ideal = 0;
			const double tslack = 1e-5 * (std::fabs((double)T) + 1e-9);
			for (int p = 0; p < N; ++p)
			{
				double u = qperf * (double)index.rho[p];
				for (int cc = 0; cc < r; ++cc)
					u += (double)zf[cc] * (double)index.Yt[(size_t)cc * N + p];
				if (u >= (double)T - tslack)
					ideal++;
			}
			std::cout << "CSIDEAL," << flag << "," << candidates_examined
				<< "," << ideal << "," << next << "," << (double)T << std::endl;
		}
		stat_urat = cnt ? (float)(urat / cnt) : 0.0f;
		stat_front = next;
	}
	else
	{
		stat_beta = stat_alpha = stat_urat = 0.0f;
		stat_front = 0;
	}

	time_sift = timer.elapsed();
}

CascadeQuery::CascadeQuery(int id, float c_, int k_, CascadeIndex& index, Preprocess& prep,
	const std::vector<mf_alsh::Res>* warm)
{
	flag = id;
	c = c_;
	k = k_;
	UB = k_;
	warm_init = warm;
	query_point = (id < prep.query_data.N && prep.query_data.val)
		? prep.query_data.val[id] : prep.data.val[id];
	candidates_examined = 0;
	points_scanned = 0;
	blocks_scanned = 0;
	cost = 0;
	costs.resize(1, 0);
	time_verify = 0;
	time_probe = 0;
	stat_beta = stat_alpha = stat_urat = 0.0f;
	stat_front = 0;

	lsh::timer timer;
	search(index, prep);
	time_total = timer.elapsed();
	cost = (int)candidates_examined;
	costs[0] = cost;
}
