#include "normlsf.h"
#include "basis.h"
#include <iostream>
#include <numeric>
#include <cmath>
#include <algorithm>
#include <cfloat>
#include <cstring>

using namespace normlsf;

static std::vector<float> random_unit_vector(int dim, std::mt19937& rng)
{
	std::normal_distribution<float> nd(0.0f, 1.0f);
	std::vector<float> v(dim);
	float sq = 0;
	for (int i = 0; i < dim; i++) {
		v[i] = nd(rng);
		sq += v[i] * v[i];
	}
	float inv = 1.0f / sqrtf(sq);
	for (int i = 0; i < dim; i++) v[i] *= inv;
	return v;
}

NormLSFIndex::NormLSFIndex(Preprocess& prep, Partition& part, float c_, int M_, float tau_, int mode_)
	: parti(&part), c(c_)
{
	N = prep.data.N;
	dim = prep.data.dim;
	g = part.num_chunk;
	data = prep.data.val;
	M = M_;
	tau = tau_;
	mode = mode_;

	const char* modestr = (mode == 0) ? "random" : "data-directed";
	std::cout << std::endl << "BUILDING NORM-LSF INDEX (M=" << M << ", tau=" << tau
		<< ", mode=" << modestr << ")..." << std::endl;
	lsh::timer timer;
	build(prep);
	std::cout << "INDEX BUILD TIME: " << timer.elapsed() << "s." << std::endl << std::endl;
}

void NormLSFIndex::build(Preprocess& prep)
{
	if (mode == 0)
		build_random(prep);
	else
		build_datadirected(prep);
}

void NormLSFIndex::build_random(Preprocess& prep)
{
	std::mt19937 rng(42);
	partitions.resize(g);

	for (int j = 0; j < g; j++)
	{
		LSFPartitionData& pd = partitions[j];
		pd.M = M;
		pd.tau = tau;
		pd.mode = 0;

		int N_j = parti->nums[j];
		pd.N_j = N_j;
		if (N_j == 0) { pd.perm = nullptr; pd.flat_data = nullptr; continue; }

		const std::vector<int>& parti_points = parti->EachParti[j];

		pd.perm = new int[N_j];
		pd.flat_data = new float[N_j * dim];
		for (int pi = 0; pi < N_j; pi++) {
			int pid = parti_points[pi];
			pd.perm[pi] = pid;
			memcpy(pd.flat_data + pi * dim, data[pid], dim * sizeof(float));
		}

		pd.directions.resize(M);
		for (int i = 0; i < M; i++)
			pd.directions[i] = random_unit_vector(dim, rng);

		std::vector<float> norms(N_j);
		for (int pi = 0; pi < N_j; pi++)
			norms[pi] = sqrtf(cal_inner_product(pd.flat_data + pi * dim, pd.flat_data + pi * dim, dim));

		pd.filters.resize(M);
		std::vector<bool> activated(N_j, false);

		for (int i = 0; i < M; i++)
		{
			float* r = pd.directions[i].data();
			LSFFilter& filter = pd.filters[i];

			for (int pi = 0; pi < N_j; pi++) {
				float cos_val = cal_inner_product(pd.flat_data + pi * dim, r, dim) / norms[pi];
				if (cos_val > tau) {
					filter.norms.push_back(norms[pi]);
					filter.pids.push_back(pi);
					activated[pi] = true;
				}
			}

			if (!filter.norms.empty()) {
				std::vector<int> idx(filter.norms.size());
				std::iota(idx.begin(), idx.end(), 0);
				std::sort(idx.begin(), idx.end(), [&](int a, int b) {
					return filter.norms[a] > filter.norms[b];
				});
				std::vector<float> sorted_norms(filter.norms.size());
				std::vector<int> sorted_pids(filter.pids.size());
				for (size_t ii = 0; ii < idx.size(); ii++) {
					sorted_norms[ii] = filter.norms[idx[ii]];
					sorted_pids[ii] = filter.pids[idx[ii]];
				}
				filter.norms = std::move(sorted_norms);
				filter.pids = std::move(sorted_pids);
			}
		}

		for (int pi = 0; pi < N_j; pi++) {
			if (!activated[pi]) {
				pd.fallback.norms.push_back(norms[pi]);
				pd.fallback.pids.push_back(pi);
			}
		}
		if (!pd.fallback.norms.empty()) {
			std::vector<int> idx(pd.fallback.norms.size());
			std::iota(idx.begin(), idx.end(), 0);
			std::sort(idx.begin(), idx.end(), [&](int a, int b) {
				return pd.fallback.norms[a] > pd.fallback.norms[b];
			});
			std::vector<float> sorted_norms(pd.fallback.norms.size());
			std::vector<int> sorted_pids(pd.fallback.pids.size());
			for (size_t ii = 0; ii < idx.size(); ii++) {
				sorted_norms[ii] = pd.fallback.norms[idx[ii]];
				sorted_pids[ii] = pd.fallback.pids[idx[ii]];
			}
			pd.fallback.norms = std::move(sorted_norms);
			pd.fallback.pids = std::move(sorted_pids);
		}
	}
}

void NormLSFIndex::build_datadirected(Preprocess& prep)
{
	partitions.resize(g);

	for (int j = 0; j < g; j++)
	{
		LSFPartitionData& pd = partitions[j];
		pd.M = M;
		pd.tau = tau;
		pd.mode = 1;

		int N_j = parti->nums[j];
		pd.N_j = N_j;
		if (N_j == 0) { pd.perm = nullptr; pd.flat_data = nullptr; continue; }

		const std::vector<int>& parti_points = parti->EachParti[j];

		pd.perm = new int[N_j];
		pd.flat_data = new float[N_j * dim];
		for (int pi = 0; pi < N_j; pi++) {
			int pid = parti_points[pi];
			pd.perm[pi] = pid;
			memcpy(pd.flat_data + pi * dim, data[pid], dim * sizeof(float));
		}

		std::vector<float> norms(N_j);
		for (int pi = 0; pi < N_j; pi++)
			norms[pi] = sqrtf(cal_inner_product(pd.flat_data + pi * dim, pd.flat_data + pi * dim, dim));

		std::vector<int> sorted_by_norm(N_j);
		std::iota(sorted_by_norm.begin(), sorted_by_norm.end(), 0);
		std::sort(sorted_by_norm.begin(), sorted_by_norm.end(), [&](int a, int b) {
			return norms[a] > norms[b];
		});

		int K = std::min(M, N_j);
		pd.directions.resize(K);
		pd.dir_norms.resize(K);
		for (int i = 0; i < K; i++) {
			int pi = sorted_by_norm[i];
			float* v = pd.flat_data + pi * dim;
			float n = norms[pi];
			pd.dir_norms[i] = n;
			pd.directions[i].resize(dim);
			for (int d = 0; d < dim; d++)
				pd.directions[i][d] = v[d] / n;
		}

		pd.filters.resize(K);
		std::vector<bool> activated(N_j, false);

		for (int i = 0; i < K; i++)
		{
			float* r = pd.directions[i].data();
			LSFFilter& filter = pd.filters[i];

			for (int pi = 0; pi < N_j; pi++) {
				float cos_val = cal_inner_product(pd.flat_data + pi * dim, r, dim) / norms[pi];
				if (cos_val > tau) {
					filter.norms.push_back(norms[pi]);
					filter.pids.push_back(pi);
					activated[pi] = true;
				}
			}

			if (!filter.norms.empty()) {
				std::vector<int> idx(filter.norms.size());
				std::iota(idx.begin(), idx.end(), 0);
				std::sort(idx.begin(), idx.end(), [&](int a, int b) {
					return filter.norms[a] > filter.norms[b];
				});
				std::vector<float> sorted_norms(filter.norms.size());
				std::vector<int> sorted_pids(filter.pids.size());
				for (size_t ii = 0; ii < idx.size(); ii++) {
					sorted_norms[ii] = filter.norms[idx[ii]];
					sorted_pids[ii] = filter.pids[idx[ii]];
				}
				filter.norms = std::move(sorted_norms);
				filter.pids = std::move(sorted_pids);
			}
		}

		for (int pi = 0; pi < N_j; pi++) {
			if (!activated[pi]) {
				pd.fallback.norms.push_back(norms[pi]);
				pd.fallback.pids.push_back(pi);
			}
		}
		if (!pd.fallback.norms.empty()) {
			std::vector<int> idx(pd.fallback.norms.size());
			std::iota(idx.begin(), idx.end(), 0);
			std::sort(idx.begin(), idx.end(), [&](int a, int b) {
				return pd.fallback.norms[a] > pd.fallback.norms[b];
			});
			std::vector<float> sorted_norms(pd.fallback.norms.size());
			std::vector<int> sorted_pids(pd.fallback.pids.size());
			for (size_t ii = 0; ii < idx.size(); ii++) {
				sorted_norms[ii] = pd.fallback.norms[idx[ii]];
				sorted_pids[ii] = pd.fallback.pids[idx[ii]];
			}
			pd.fallback.norms = std::move(sorted_norms);
			pd.fallback.pids = std::move(sorted_pids);
		}
	}
}

NormLSFIndex::~NormLSFIndex()
{
	for (auto& pd : partitions) {
		delete[] pd.perm;
		delete[] pd.flat_data;
	}
}

NormLSFQuery::NormLSFQuery(int id, float c_, int k_, NormLSFIndex& index, Preprocess& prep, int ub)
{
	flag = id;
	c = c_;
	k = k_;
	UB = ub;
	query_point = prep.data.val[id];
	inp_k = -FLT_MAX;
	candidates_examined = 0;
	cost = 0;
	costs.resize(index.g, 0);
	M = index.M;
	tau = index.tau;
	mode = index.mode;

	time_verify = 0;
	time_probe = 0;

	query_norm = sqrtf(cal_inner_product(query_point, query_point, index.dim));

	lsh::timer timer;
	search(index, prep);
	time_total = timer.elapsed();
}

void NormLSFQuery::search(NormLSFIndex& index, Preprocess& prep)
{
	lsh::timer timer;

	std::priority_queue<mf_alsh::Res> heap;
	int heap_size = 0;
	std::vector<bool> examined(index.N, false);

	float c_inv = 1.0f / c;
	float qn = query_norm;
	float* q = query_point;
	int d = index.dim;

	for (int t = index.g - 1; t >= 0; t--)
	{
		float M_t = index.parti->MaxLen[t];
		if (index.parti->nums[t] == 0) continue;
		if (heap_size == UB && qn * M_t < inp_k * c_inv) break;

		LSFPartitionData& pd = index.partitions[t];

		if (pd.N_j < 200 || pd.filters.empty()) {
			for (int pi = 0; pi < pd.N_j; pi++) {
				int pid = pd.perm[pi];
				if (examined[pid]) continue;
				float inp = cal_inner_product(q, pd.flat_data + pi * d, d);
				examined[pid] = true;
				candidates_examined++;
				costs[t]++;
				if (heap_size < UB) {
					heap.push(mf_alsh::Res(pid, inp));
					heap_size++;
				}
				else if (inp > heap.top().inp) {
					heap.pop();
					heap.push(mf_alsh::Res(pid, inp));
				}
				if (heap_size == UB) inp_k = heap.top().inp;
			}
			continue;
		}

		int K = (int)pd.filters.size();
		std::vector<std::pair<float, int>> scores(K);
		float tau_sq = tau * tau;
		float one_minus_tau_sq = 1.0f - tau_sq;

		for (int i = 0; i < K; i++)
		{
			float dot = cal_inner_product(q, pd.directions[i].data(), d);
			float s = dot / qn;
			scores[i] = { s, i };
		}

		std::sort(scores.begin(), scores.end(),
			[](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });

		for (auto& sc : scores)
		{
			float s = sc.first;
			int fi = sc.second;
			LSFFilter& filter = pd.filters[fi];
			if (filter.norms.empty()) continue;

			float one_minus_s_sq = 1.0f - s * s;
			// The two-sided rejection certificate of the paper applies to a
			// list member only when s <= tau.  For s > tau the query lies on
			// the same side of the filter boundary as the list, so the only
			// valid bound is the plain Cauchy-Schwarz/norm bound (F = 1).
			float F = 1.0f;
			if (s <= tau)
				F = tau * s + sqrtf(one_minus_tau_sq * one_minus_s_sq);

			if (heap_size == UB) {
				float bound_factor = qn * filter.norms[0] * F;
				if (bound_factor < inp_k * c_inv) break;
			}

			for (size_t pi = 0; pi < filter.norms.size(); pi++)
			{
				int local_pi = filter.pids[pi];
				int pid = pd.perm[local_pi];
				if (examined[pid]) continue;

				if (heap_size == UB) {
					float bound_factor = qn * filter.norms[pi] * F;
					if (bound_factor < inp_k * c_inv) break;
				}

				float inp = cal_inner_product(q, pd.flat_data + local_pi * d, d);
				examined[pid] = true;
				candidates_examined++;
				costs[t]++;

				if (heap_size < UB) {
					heap.push(mf_alsh::Res(pid, inp));
					heap_size++;
					if (heap_size == UB) inp_k = heap.top().inp;
				}
				else if (inp > heap.top().inp) {
					heap.pop();
					heap.push(mf_alsh::Res(pid, inp));
					inp_k = heap.top().inp;
				}
			}
		}

		LSFFilter& fb = pd.fallback;
		if (!fb.norms.empty() && !(heap_size == UB && qn * fb.norms[0] < inp_k * c_inv))
		{
			for (size_t pi = 0; pi < fb.norms.size(); pi++)
			{
				int local_pi = fb.pids[pi];
				int pid = pd.perm[local_pi];
				if (examined[pid]) continue;

				if (heap_size == UB && qn * fb.norms[pi] < inp_k * c_inv) break;

				float inp = cal_inner_product(q, pd.flat_data + local_pi * d, d);
				examined[pid] = true;
				candidates_examined++;
				costs[t]++;

				if (heap_size < UB) {
					heap.push(mf_alsh::Res(pid, inp));
					heap_size++;
					if (heap_size == UB) inp_k = heap.top().inp;
				}
				else if (inp > heap.top().inp) {
					heap.pop();
					heap.push(mf_alsh::Res(pid, inp));
					inp_k = heap.top().inp;
				}
			}
		}
	}

	res.clear();
	res.resize(heap_size);
	int rr = heap_size - 1;
	while (rr >= 0) {
		res[rr] = heap.top();
		heap.pop();
		rr--;
	}

	time_sift = timer.elapsed();
}

NormLSFQuery::~NormLSFQuery()
{
}
