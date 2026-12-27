#pragma once
#include <string>
#include "Preprocess.h"
#include "mf_alsh.h"
#include "performance.h"
#include "basis.h"

#include <iostream>
#include <fstream>
#include <cmath>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <string.h>
#include <cstring>
#include <chrono>

struct resOutput
{
	std::string algName;
	int L;
	int K;
	float c;
	float time;
	float recall;
	float ratio;
	float cost;
	float kRatio;
};

extern std::string data_fold, index_fold;
extern std::string data_fold1, data_fold2;

#if defined(unix) || defined(__unix__)
inline void localtime_s(tm* ltm, time_t* now) {}
#endif

// A comma-separated k ladder from an environment variable, e.g.
// FARGO_KS=1,10,20,...,100.  An unset or empty variable yields no ladder and
// leaves the original reporting path unchanged.
inline std::vector<int> topk_ks_from_env(const char* name)
{
	std::vector<int> ks;
	const char* s = std::getenv(name);
	if (!s || !*s) return ks;
	std::stringstream ss(s);
	std::string tok;
	while (std::getline(ss, tok, ',')) {
		int v = std::atoi(tok.c_str());
		if (v > 0) ks.push_back(v);
	}
	return ks;
}

// Number of ids shared by the first k returned results and the first k ground
// truth ids.  Result ids and .ben ids are both zero-based.
inline int topk_hits(const std::vector<mf_alsh::Res>& res, const int* gt, int k)
{
	int n = (int)res.size();
	if (n > k) n = k;
	int hits = 0;
	for (int i = 0; i < n; ++i) {
		int id = res[i].id;
		for (int j = 0; j < k; ++j) {
			if (gt[j] == id) { ++hits; break; }
		}
	}
	return hits;
}

inline resOutput Alg0_mfalsh(mf_alsh::Hash& myslsh, float c_, int m_, int k_, int L_, int K_, Preprocess& prep,
	int Qnum = 100, float** query_data_val = nullptr, const std::string& ds = "")
{
	std::string query_result = ("results/MF_ALSH_result.csv");

	lsh::timer timer;
	std::cout << std::endl << "RUNNING QUERY ..." << std::endl;

	lsh::progress_display pd(Qnum);
	Performance<mf_alsh::Query> perform;
	std::vector<int> ks = topk_ks_from_env("FARGO_KS");
	std::vector<long long> hits(ks.size(), 0);
	std::vector<double> kratio(ks.size(), 0.0);
	lsh::timer timer1;
	for (int j = 0; j < Qnum; j++)
	{
		mf_alsh::Query query(j, c_, k_, myslsh, prep, m_,
			query_data_val ? query_data_val[j] : nullptr);
		perform.update(query, prep);
		for (size_t q = 0; q < ks.size(); ++q) {
			hits[q] += topk_hits(query.res, prep.benchmark.indice[query.flag], ks[q]);
			const int m = std::min(ks[q], (int)query.res.size());
			double rr = 0.0;
			for (int g = 0; g < m; ++g)
				rr += (double)query.res[g].inp /
					std::max((double)prep.benchmark.innerproduct[query.flag][g], 1e-12);
			kratio[q] += rr / ks[q];
		}
		++pd;
	}

	float mean_time = (float)perform.time_total / perform.num;
	std::cout << "AVG QUERY TIME:    " << mean_time * 1000 << "ms." << std::endl << std::endl;
	std::cout << "AVG RECALL:        " << ((float)perform.NN_num) / (perform.num * k_) << std::endl;
	std::cout << "AVG RATIO:         " << ((float)perform.ratio) / (perform.res_num) << std::endl;
	if (!ks.empty()) {
		std::cout << std::setprecision(9);
		for (size_t q = 0; q < ks.size(); ++q)
			std::cout << "FARGOK," << ds << "," << m_ << "," << ks[q] << ","
				<< mean_time * 1000 << ","
				<< (double)hits[q] / ((double)perform.num * ks[q]) << std::endl;
		for (size_t q = 0; q < ks.size(); ++q)
			std::cout << "FARGOKR," << ds << "," << m_ << "," << ks[q] << ","
				<< kratio[q] / (double)perform.num << std::endl;
	}

	time_t now = time(0);
	tm* ltm = new tm[1];
	localtime_s(ltm, &now);

	resOutput res;
	res.algName = "FARGO";
	res.L = myslsh.L;
	res.K = myslsh.K;
	res.c=c_;
	res.time = mean_time * 1000;
	res.recall = ((float)perform.NN_num) / (perform.num * k_);
	res.ratio = ((float)perform.ratio) / (perform.res_num);
	res.cost = ((float)perform.cost) / ((long long)perform.num * (long long)myslsh.N);
	res.kRatio=perform.kRatio/perform.num;
	//delete[] ltm;
	return res;
}

void saveAndShow(float c, int k, std::string& dataset, std::vector<resOutput>& res);
