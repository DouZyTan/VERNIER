#include "normrank.h"
#include "basis.h"
#include <iostream>
#include <numeric>
#include <cmath>
#include <algorithm>
#include <cfloat>
#include <cstring>
#include <cstdlib>

using namespace normrank;

NormRankIndex::NormRankIndex(Preprocess& prep, Partition& part, float c_)
	: parti(&part), c(c_)
{
	N = prep.data.N;
	dim = prep.data.dim;
	g = part.num_chunk;
	data = prep.data.val;

	std::cout << std::endl << "BUILDING NORMRANK INDEX..." << std::endl;
	lsh::timer timer;
	build_bands(prep);
	std::cout << "INDEX BUILD TIME: " << timer.elapsed() << "s." << std::endl << std::endl;
}

void NormRankIndex::build_bands(Preprocess& prep)
{
	indices.resize(g);

	flat_data = new float[N * dim];
	perm.resize(N);

	int d = dim;
	size_t col = 0;
	for (int j = 0; j < g; j++)
	{
		PartitionIndex& idx = indices[j];
		idx.partition_id = j;
		idx.M_j = parti->MaxLen[j];
		idx.m_j = (j > 0) ? parti->MaxLen[j - 1] : idx.M_j * 0.01f;

		int N_j = parti->nums[j];
		if (N_j == 0) { continue; }

		const std::vector<int>& parti_points = parti->EachParti[j];
		int num_bands = std::max(4, (int)sqrtf((float)N_j) / 3);
		num_bands = std::min(num_bands, 10);
		if (num_bands > N_j) num_bands = N_j;
		if (const char* fb = std::getenv("NR_FORCE_BANDS")) {
			num_bands = std::atoi(fb);
			if (num_bands < 1) num_bands = 1;
			if (num_bands > N_j) num_bands = N_j;
		}

		float* sq = prep.SquareLen;
		std::vector<std::pair<float, int>> norms;
		norms.reserve(N_j);
		for (int pi = 0; pi < N_j; pi++) {
			int pid = parti_points[pi];
			float nrm = sqrtf(sq[pid]);
			norms.push_back({ nrm, pi });
		}
		std::sort(norms.begin(), norms.end(),
			[](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });

		idx.bands.resize(num_bands);
		int pts_per_band = N_j / num_bands;
		int band_idx = 0;
		for (int pi = 0; pi < N_j; pi++) {
			int local_pi = norms[pi].second;
			int pid = parti_points[local_pi];
			float nrm = norms[pi].first;

			memcpy(flat_data + (size_t)col * dim, data[pid], dim * sizeof(float));
			perm[col] = pid;

			idx.bands[band_idx].points.push_back({ nrm, pid, (int)col });
			if (pi % pts_per_band == 0) idx.bands[band_idx].band_high = nrm;
			idx.bands[band_idx].band_low = nrm;
			if ((pi + 1) % pts_per_band == 0 && band_idx < num_bands - 1)
				band_idx++;

			col++;
		}
	}
}

NormRankIndex::~NormRankIndex()
{
	delete[] flat_data;
}

NormRankQuery::NormRankQuery(int id, float c_, int k_, NormRankIndex& index, Preprocess& prep, int ub, float norm_low_)
{
	flag = id;
	c = c_;
	k = k_;
	UB = ub;
	norm_low = norm_low_;
	query_point = (id < prep.query_data.N && prep.query_data.val)
		? prep.query_data.val[id] : prep.data.val[id];
	inp_k = -FLT_MAX;
	candidates_examined = 0;
	partition_tests = 0;
	band_tests = 0;
	object_tests = 0;
	cost = 0;
	costs.resize(index.g, 0);

	time_verify = 0;
	time_probe = 0;
	query_norm = sqrtf(cal_inner_product(query_point, query_point, index.dim));

	lsh::timer timer;
	search(index, prep);
	time_total = timer.elapsed();
}

static inline float ip(const float* a, const float* b, int d)
{
	float s = 0;
	for (int i = 0; i < d; i++) s += a[i] * b[i];
	return s;
}

void NormRankQuery::search(NormRankIndex& index, Preprocess& prep)
{
	lsh::timer timer;

	std::priority_queue<mf_alsh::Res> heap;
	int heap_size = 0;

	float c_inv = 1.0f / c;
	float qn = query_norm;
	float* q = query_point;
	int d = index.dim;
	int g = index.g;
	bool no_obj = std::getenv("NR_NO_OBJECT_TEST") != nullptr;

	for (int t = g - 1; t >= 0; t--)
	{
		if (index.parti->nums[t] == 0) continue;
		partition_tests++;
		float M_t = sqrtf(index.parti->MaxLen[t]);
		if (heap_size == UB && qn * M_t < inp_k * c_inv) break;
		if (M_t < norm_low) break;

		PartitionIndex& pi = index.indices[t];
		for (auto& band : pi.bands)
		{
			if (band.points.empty()) continue;
			band_tests++;
			if (heap_size == UB && qn * band.band_high < inp_k * c_inv) break;

			for (auto& np : band.points) {
				if (!no_obj && heap_size == UB) object_tests++;
				if (!no_obj && heap_size == UB && qn * np.norm < inp_k * c_inv) break;

				float inp_val = cal_inner_product(q, index.flat_data + (size_t)np.flat_idx * d, d);
				candidates_examined++;
				costs[t]++;

				if (heap_size < UB) {
					heap.push(mf_alsh::Res(np.pid, inp_val));
					heap_size++;
					if (heap_size == UB) inp_k = heap.top().inp;
				}
				else if (inp_val > heap.top().inp) {
					heap.pop();
					heap.push(mf_alsh::Res(np.pid, inp_val));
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

NormRankQuery::~NormRankQuery()
{
}
