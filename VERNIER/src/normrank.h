#pragma once
#include "Preprocess.h"
#include "mf_alsh.h"
#include <vector>
#include <queue>
#include <algorithm>
#include <cmath>
#include <cfloat>

namespace normrank
{
	struct NormPoint
	{
		float norm;
		int pid;
		int flat_idx;
	};

	struct NormBand
	{
		float band_low;
		float band_high;
		std::vector<NormPoint> points;
	};

	struct PartitionIndex
	{
		int partition_id;
		float M_j;
		float m_j;
		int flat_offset;
		std::vector<float> centroid;
		std::vector<NormBand> bands;
	};

	class NormRankIndex
	{
	public:
		int N;
		int dim;
		int g;
		float c;
		float** data;
		Partition* parti;
		std::vector<PartitionIndex> indices;
		std::vector<int> perm;
		float* flat_data;

		NormRankIndex(Preprocess& prep, Partition& part, float c_);
		void build_bands(Preprocess& prep);
		~NormRankIndex();
	};

	class NormRankQuery
	{
	public:
		int flag;
		int k;
		int UB;
		float c;
		float inp_k;
		float query_norm;
		float* query_point;
		float norm_low;
		std::vector<mf_alsh::Res> res;
		int candidates_examined;
		long long partition_tests;
		long long band_tests;
		long long object_tests;
		float time_total;
		float time_sift;
		float time_verify;
		float time_probe;
		int cost;
		std::vector<int> costs;

		NormRankQuery(int id, float c_, int k_, NormRankIndex& index, Preprocess& prep, int ub = 100, float norm_low_ = 0.0f);
		void search(NormRankIndex& index, Preprocess& prep);
		~NormRankQuery();
	};
}
