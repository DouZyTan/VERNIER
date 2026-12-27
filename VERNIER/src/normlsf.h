#pragma once
#include "Preprocess.h"
#include "mf_alsh.h"
#include <vector>
#include <queue>
#include <algorithm>
#include <cmath>
#include <cfloat>
#include <random>

namespace normlsf
{
	struct LSFFilter
	{
		std::vector<float> norms;
		std::vector<int> pids;
	};

	struct LSFPartitionData
	{
		int M;
		float tau;
		int mode; // 0=random, 1=data-directed
		std::vector<std::vector<float>> directions;
		std::vector<float> dir_norms;
		std::vector<LSFFilter> filters;
		LSFFilter fallback;
		int N_j;
		int* perm;
		float* flat_data;
	};

	class NormLSFIndex
	{
	public:
		int N;
		int dim;
		int g;
		int M;
		float tau;
		int mode;
		float c;
		float** data;
		Partition* parti;
		std::vector<LSFPartitionData> partitions;

		NormLSFIndex(Preprocess& prep, Partition& part, float c_, int M_ = 30, float tau_ = 0.3f, int mode_ = 1);
		void build(Preprocess& prep);
		~NormLSFIndex();

	private:
		void build_random(Preprocess& prep);
		void build_datadirected(Preprocess& prep);
	};

	class NormLSFQuery
	{
	public:
		int flag;
		int k;
		int UB;
		float c;
		float inp_k;
		float query_norm;
		float* query_point;
		int M;
		float tau;
		int mode;

		std::vector<mf_alsh::Res> res;
		int candidates_examined;
		float time_total;
		float time_sift;
		float time_verify;
		float time_probe;
		int cost;
		std::vector<int> costs;

		NormLSFQuery(int id, float c_, int k_, NormLSFIndex& index, Preprocess& prep, int ub = 200);
		void search(NormLSFIndex& index, Preprocess& prep);
		~NormLSFQuery();
	};
}
