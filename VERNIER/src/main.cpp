#include <iostream>
#include <fstream>
#include <cmath>
#include <chrono>
#include <ctime>
#include <functional>
#include <iomanip>
#include <sstream>
#include <string.h>
#include <cstring>
#include <cstdlib>
#include <chrono>

#include "Preprocess.h"
#include "mf_alsh.h"
#include "normrank.h"
#include "cascade.h"
#include "basis.h"
#include "alg.h"
#include "normlsf.h"

extern std::string data_fold, index_fold;
extern std::string data_fold1, data_fold2;

static std::string env_or(const char* name, const std::string& fallback)
{
	const char* value = std::getenv(name);
	return (value && *value) ? std::string(value) : fallback;
}

static std::string with_trailing_slash(std::string path)
{
	if (!path.empty() && path[path.size() - 1] != '/') path += '/';
	return path;
}

// Dataset locations are configurable for portable builds.  With no overrides
// the original campaign paths are preserved.
static std::string resolve_data_dir(const std::string& subdir, const std::string& fallback)
{
	const char* root = std::getenv("VERNIER_DATA_ROOT");
	if (root && *root) return with_trailing_slash(std::string(root)) + subdir + "/";
	return fallback;
}

static std::string resolve_gt_file(const std::string& name, const std::string& fallback)
{
	const char* root = std::getenv("VERNIER_GT_ROOT");
	if (root && *root) return with_trailing_slash(std::string(root)) + name;
	return fallback;
}

template <class Query>
void run_benchmark(const std::string& label, Preprocess& prep, int Qnum, int k, int UB,
	std::vector<resOutput>& res, float c, int L, int K,
	std::function<Query(int)> query_factory)
{
	lsh::timer timer;
	Performance<Query> perform;
	lsh::progress_display pd(Qnum);
	float time_total = 0;

	for (int j = 0; j < Qnum; j++)
	{
		Query query = query_factory(j);
		perform.update(query, prep);
		++pd;
	}

	float mean_time = (float)perform.time_total / perform.num;
	float recall = ((float)perform.NN_num) / (perform.num * k);
	float ratio = ((float)perform.ratio) / (perform.res_num);

	std::cout << label << " AVG TIME: " << mean_time * 1000 << "ms" << std::endl;
	std::cout << label << " AVG RECALL: " << recall << std::endl;
	std::cout << label << " AVG RATIO: " << ratio << std::endl;

	res.push_back({ label, L, K, c, mean_time * 1000, recall, ratio,
		(float)perform.cost / ((long long)perform.num * (long long)prep.data.N), 0 });
}

static std::vector<int> normrank_ubs()
{
	const char* s = std::getenv("NR_UBS");
	std::vector<int> ubs;
	if (!s || !*s) {
		ubs = { 50, 100, 200, 500, 1000, 2000, 5000, 10000 };
		return ubs;
	}
	std::stringstream ss(s);
	std::string tok;
	while (std::getline(ss, tok, ',')) {
		int v = std::atoi(tok.c_str());
		if (v > 0) ubs.push_back(v);
	}
	if (ubs.empty()) ubs.push_back(100);
	return ubs;
}

// Requested prefix ladder for the k-sweep figures.  The mode is opt-in so the
// campaign runners that fix k=100 keep their original output.
static std::vector<int> ksweep_ks()
{
	const char* s = std::getenv("KSWEEP_KS");
	std::vector<int> ks;
	if (!s || !*s) return ks;
	std::stringstream ss(s);
	std::string tok;
	while (std::getline(ss, tok, ',')) {
		int v = std::atoi(tok.c_str());
		if (v > 0) ks.push_back(v);
	}
	return ks;
}

static float normrank_avg_bands(normrank::NormRankIndex& nr)
{
	long long total = 0;
	int nonempty = 0;
	for (int j = 0; j < nr.g; j++) {
		if (nr.indices[j].bands.empty()) continue;
		total += (long long)nr.indices[j].bands.size();
		nonempty++;
	}
	return nonempty ? (float)total / nonempty : 0.0f;
}

static void run_normrank_benchmark(const std::string& dataset, const std::string& tag,
	normrank::NormRankIndex& nr, Preprocess& prep, int Qnum, int k, float c,
	float norm_low, const std::vector<int>& ubs, int reps)
{
	std::vector<int> ks = topk_ks_from_env("NR_KS");
	for (size_t ui = 0; ui < ubs.size(); ui++) {
		int ub = ubs[ui];
		for (int r = 0; r < reps; r++) {
			Performance<normrank::NormRankQuery> perform;
			std::vector<long long> hits(ks.size(), 0);
			std::vector<double> kratio(ks.size(), 0.0);
			long long ip = 0, pt = 0, bt = 0, ot = 0;
			for (int j = 0; j < Qnum; j++) {
				normrank::NormRankQuery query(j, c, k, nr, prep, ub, norm_low);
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
				ip += query.candidates_examined;
				pt += query.partition_tests;
				bt += query.band_tests;
				ot += query.object_tests;
			}
			float mean_time = (float)perform.time_total / perform.num;
			float recall = ((float)perform.NN_num) / (perform.num * k);
			float ratio = ((float)perform.ratio) / perform.res_num;
			std::cout << "NROUT," << dataset << "," << tag << ","
				<< ub << "," << r << ","
				<< mean_time * 1000 << "," << recall << "," << ratio << ","
				<< ip << "," << pt << "," << bt << "," << ot << std::endl;
			if (!ks.empty()) {
				std::cout << std::setprecision(9);
				for (size_t q = 0; q < ks.size(); ++q) {
					std::cout << "NRK," << dataset << "," << tag << ","
						<< ub << "," << r << "," << ks[q] << ","
						<< mean_time * 1000 << ","
						<< (double)hits[q] / ((double)perform.num * ks[q])
						<< std::endl;
					std::cout << "NRKR," << dataset << "," << tag << ","
						<< ub << "," << r << "," << ks[q] << ","
						<< kratio[q] / (double)perform.num
						<< std::endl;
				}
			}
		}
	}
}

// One build, then one query per requested k with the candidate budget equal to
// k.  This measures a genuine time-vs-k curve: the query object receives kk as
// both the requested prefix and the NormRank band budget.
static void run_normrank_ksweep(const std::string& dataset, const std::string& tag,
	normrank::NormRankIndex& nr, Preprocess& prep, int Qnum, float c,
	float norm_low, const std::vector<int>& ks, int reps)
{
	std::cout << std::setprecision(9);
	for (size_t ki = 0; ki < ks.size(); ++ki) {
		const int kk = ks[ki];
		double time_sum = 0.0;
		double ratio_sum = 0.0;
		long long hits = 0;
		long long nq = 0;
		for (int r = 0; r < reps; ++r) {
			for (int j = 0; j < Qnum; j++) {
				normrank::NormRankQuery query(j, c, kk, nr, prep, kk, norm_low);
				time_sum += query.time_total;
				hits += topk_hits(query.res, prep.benchmark.indice[query.flag], kk);
				const int m = std::min(kk, (int)query.res.size());
				double rr = 0.0;
				for (int g = 0; g < m; ++g)
					rr += (double)query.res[g].inp /
						std::max((double)prep.benchmark.innerproduct[query.flag][g], 1e-12);
				ratio_sum += rr / (double)kk;
				++nq;
			}
		}
		std::cout << "NRKSW," << dataset << "," << tag << "," << kk << ","
			<< (time_sum / (double)nq) * 1000.0 << ","
			<< (double)hits / ((double)nq * kk) << ","
			<< ratio_sum / (double)nq << std::endl;
	}
}

struct SweepArm
{
	const char* tag;
	int blocks;
	const char* bands;   // nullptr = leave the calibrated rule in place
	bool no_object;
};

static Partition* make_partition(int blocks, float c, Preprocess& prep)
{
	if (blocks > 0)
		return reinterpret_cast<Partition*>(new PartitionNR(blocks, prep));
	return new Partition(c, prep);
}

static void destroy_partition(Partition* p, int blocks)
{
	if (blocks > 0) delete reinterpret_cast<PartitionNR*>(p);
	else delete p;
}

// E1: load the collection once, then build and query the five resolution
// configurations in the same process.  This avoids re-reading multi-GB
// collections for every arm; the index is rebuilt for each arm.
static void run_resolution_sweep(const std::string& dataset, Preprocess& prep,
	int Qnum, int k, float c, float norm_low,
	const std::vector<int>& ubs, int reps)
{
	const SweepArm arms[] = {
		{ "scan_g1b1",            1, "1",    false },
		{ "bands_g1bauto",        1, nullptr, false },
		{ "parts_gautob1",        0, "1",    false },
		{ "bandonly_gautobauto",  0, nullptr, true  },
		{ "full_gautobauto",      0, nullptr, false },
	};

	std::cout << std::setprecision(9);
	for (size_t ai = 0; ai < sizeof(arms) / sizeof(arms[0]); ai++) {
		const SweepArm& arm = arms[ai];
		if (arm.bands) setenv("NR_FORCE_BANDS", arm.bands, 1);
		else unsetenv("NR_FORCE_BANDS");
		if (arm.no_object) setenv("NR_NO_OBJECT_TEST", "1", 1);
		else unsetenv("NR_NO_OBJECT_TEST");

		Partition* part = make_partition(arm.blocks, c, prep);
		lsh::timer build_timer;
		build_timer.restart();
		{
			normrank::NormRankIndex nr(prep, *part, c);
			float build_ms = build_timer.elapsed() * 1000.0f;
			std::cout << "NRBUILD," << dataset << "," << arm.tag << ","
				<< nr.g << "," << normrank_avg_bands(nr) << ","
				<< build_ms << "," << prep.data.N << "," << prep.data.dim << ","
				<< k << "," << c << "," << Qnum << std::endl;
			run_normrank_benchmark(dataset, arm.tag, nr, prep,
				Qnum, k, c, norm_low, ubs, reps);
		}
		destroy_partition(part, arm.blocks);
	}
	unsetenv("NR_FORCE_BANDS");
	unsetenv("NR_NO_OBJECT_TEST");
}

	int main(int argc, char const* argv[])
{
	std::string dataset = "audio";
	std::string algorithm = "both";
	int blocks = 0;
	if (argc > 1) dataset = argv[1];
	if (argc > 2) algorithm = argv[2];
	if (argc > 3) blocks = atoi(argv[3]);

	float c = 0.8f;
	int k = 50;
	int Qnum = 100;
	float norm_low = 0.0f;
	if (argc > 4) Qnum = atoi(argv[4]);
	if (argc > 5) c = atof(argv[5]);
	if (argc > 6) norm_low = atof(argv[6]);

	Preprocess* prep = nullptr;
	Partition* parti = nullptr;

	if (dataset == "gist")
	{
		std::string gist_dir = resolve_data_dir("gist", "/mnt/d/Datasets/gist/");
		std::string base_file = gist_dir + "gist_base.fvecs";
		std::string query_file = gist_dir + "gist_query.fvecs";

		k = 100;

		std::cout << "=== GIST ===" << std::endl;
		std::cout << "Base: " << base_file << std::endl;
		std::cout << "Queries: " << query_file << " (first " << Qnum << ")" << std::endl;
		std::cout << "c = " << c << ", k = " << k << std::endl << std::endl;

		prep = new Preprocess(base_file, "", query_file);
		parti = (blocks > 0) ? (Partition*)new PartitionNR(blocks, *prep) : (Partition*)new Partition(c, *prep);
	}
	else if (dataset == "dbpedia")
	{
		std::string data_dir = resolve_data_dir("dbpedia-1536-1M", "/mnt/d/Datasets/dbpedia-1536-1M/");
		std::string base_file = data_dir + "dbpedia-1536-1M_base.fvecs";
		std::string query_file = data_dir + "dbpedia_query.fvecs";
		std::string ben_file = data_dir + "dbpedia-1536-1M.ben";

		k = 100;

		std::cout << "=== DBPEDIA ===" << std::endl;
		std::cout << "Base: " << base_file << std::endl;
		std::cout << "Queries: " << query_file << " (first " << Qnum << ")" << std::endl;
		std::cout << "c = " << c << ", k = " << k << std::endl << std::endl;

		prep = new Preprocess(base_file, ben_file, query_file);
		parti = (blocks > 0) ? (Partition*)new PartitionNR(blocks, *prep) : (Partition*)new Partition(c, *prep);
	}
	else if (dataset == "tiny5m")
	{
		std::string tiny_dir = resolve_data_dir("tiny5m", "/mnt/d/Datasets/tiny5m/");
		std::string base_file = tiny_dir + "tiny5m_base.fvecs";
		std::string query_file = tiny_dir + "tiny5m_query.fvecs";
		std::string ben_file = tiny_dir + "tiny5m_mips.ben";

		k = 100;

		std::cout << "=== TINY5M ===" << std::endl;
		std::cout << "Base: " << base_file << std::endl;
		std::cout << "Queries: " << query_file << " (first " << Qnum << ")" << std::endl;
		std::cout << "c = " << c << ", k = " << k << std::endl << std::endl;

		prep = new Preprocess(base_file, ben_file, query_file);
		parti = (blocks > 0) ? (Partition*)new PartitionNR(blocks, *prep) : (Partition*)new Partition(c, *prep);
	}
	else if (dataset == "deep100m")
	{
		std::string dir = "C:\\data\\deep100M\\";
		std::string base_file = dir + "learn.100M.fbin";
		std::string query_file = dir + "query.public.10K.fbin";
		std::string ben_file = dir + "gt_100.ivecs";

		k = 100;

		std::cout << "=== DEEP100M ===" << std::endl;
		std::cout << "Base: " << base_file << std::endl;
		std::cout << "Queries: " << query_file << " (first " << Qnum << ")" << std::endl;
		std::cout << "c = " << c << ", k = " << k << std::endl << std::endl;

		prep = new Preprocess(base_file, ben_file, query_file);
		parti = (blocks > 0) ? (Partition*)new PartitionNR(blocks, *prep) : (Partition*)new Partition(c, *prep);
	}
	else if (dataset == "sift100m")
	{
		std::string dir = "C:\\data\\sift100M\\";
		std::string base_file = dir + "learn.100M.u8bin";
		std::string query_file = dir + "query.public.10K.u8bin";
		std::string ben_file = dir + "gt_100.ivecs";

		k = 100;

		std::cout << "=== SIFT100M ===" << std::endl;
		std::cout << "Base: " << base_file << std::endl;
		std::cout << "Queries: " << query_file << " (first " << Qnum << ")" << std::endl;
		std::cout << "c = " << c << ", k = " << k << std::endl << std::endl;

		prep = new Preprocess(base_file, ben_file, query_file);
		parti = (blocks > 0) ? (Partition*)new PartitionNR(blocks, *prep) : (Partition*)new Partition(c, *prep);
	}
	else if (dataset == "tiny80m")
	{
		std::string tiny_dir = "D:\\Datasets\\tiny80m\\";
		std::string base_file = tiny_dir + "tiny80M_base.fvecs";
		std::string query_file = tiny_dir + "tiny80M_query.fvecs";
		std::string ben_file = tiny_dir + "tiny80M_groundtruth.ivecs";

		k = 100;

		std::cout << "=== TINY80M ===" << std::endl;
		std::cout << "Base: " << base_file << std::endl;
		std::cout << "Queries: " << query_file << " (first " << Qnum << ")" << std::endl;
		std::cout << "c = " << c << ", k = " << k << std::endl << std::endl;

		prep = new Preprocess(base_file, ben_file, query_file);
		parti = (blocks > 0) ? (Partition*)new PartitionNR(blocks, *prep) : (Partition*)new Partition(c, *prep);
	}
	else if (dataset == "sift10m")
	{
		std::string dir = resolve_data_dir("DL10M", "/mnt/d/Datasets/DL10M/");
		std::string base_file = dir + "sift10m_base.u8bin";
		std::string query_file = dir + "sift10m_query.u8bin";
		std::string ben_file = resolve_gt_file("sift10m.ben",
			"/mnt/d/TotalCode/FARGO-main/tmp/prep10m/sift10m.ben");

		k = 100;

		std::cout << "=== SIFT10M ===" << std::endl;
		std::cout << "Base: " << base_file << std::endl;
		std::cout << "Queries: " << query_file << " (first " << Qnum << ")" << std::endl;
		std::cout << "c = " << c << ", k = " << k << std::endl << std::endl;

		prep = new Preprocess(base_file, ben_file, query_file);
		parti = (blocks > 0) ? (Partition*)new PartitionNR(blocks, *prep) : (Partition*)new Partition(c, *prep);
	}
	else if (dataset == "spacev10m")
	{
		std::string dir = resolve_data_dir("SPACEV10m", "/mnt/d/Datasets/SPACEV10m/");
		std::string base_file = dir + "spacev10m_base.fvecs";
		std::string query_file = dir + "query.fvecs";
		std::string ben_file = resolve_gt_file("spacev10m.ben",
			"/mnt/d/TotalCode/FARGO-main/tmp/prep10m/spacev10m.ben");

		k = 100;

		std::cout << "=== SPACEV10M ===" << std::endl;
		std::cout << "Base: " << base_file << std::endl;
		std::cout << "Queries: " << query_file << " (first " << Qnum << ")" << std::endl;
		std::cout << "c = " << c << ", k = " << k << std::endl << std::endl;

		prep = new Preprocess(base_file, ben_file, query_file);
		parti = (blocks > 0) ? (Partition*)new PartitionNR(blocks, *prep) : (Partition*)new Partition(c, *prep);
	}
	else if (dataset == "text2image10m")
	{
		std::string dir = resolve_data_dir("text2image", "/mnt/d/Datasets/text2image/");
		std::string base_file = dir + "base.10M.fbin";
		std::string query_file = dir + "text2image_query.fvecs";
		std::string ben_file = resolve_gt_file("text2image10m.ben",
			"/mnt/d/TotalCode/FARGO-main/tmp/prep10m/text2image10m.ben");

		k = 100;
		// The 100 queries are the last 100 rows of the base and the ground
		// truth excludes the self-match, so drop those rows from the index
		// instead of returning the query itself as its own neighbour.
		g_row_limit = 9999900;

		std::cout << "=== TEXT2IMAGE10M ===" << std::endl;
		std::cout << "Base: " << base_file << std::endl;
		std::cout << "Queries: " << query_file << " (first " << Qnum << ")" << std::endl;
		std::cout << "c = " << c << ", k = " << k << std::endl << std::endl;

		prep = new Preprocess(base_file, ben_file, query_file);
		parti = (blocks > 0) ? (Partition*)new PartitionNR(blocks, *prep) : (Partition*)new Partition(c, *prep);
	}
	else if (dataset == "audio")
	{
		// The audio collection uses the legacy header-prefixed base file and
		// its precomputed benchmark.  VERNIER_AUDIO_DIR points to the directory
		// containing audio.data_new and MIPS/audio.ben.
		std::string dir = with_trailing_slash(env_or("VERNIER_AUDIO_DIR", "./../../wd/dataset/"));
		std::string base_file = dir + "audio.data";
		std::string ben_file = dir + "MIPS/audio.ben";

		k = 50;

		std::cout << "=== AUDIO ===" << std::endl;
		std::cout << "Base: " << base_file << "_new" << std::endl;
		std::cout << "c = " << c << ", k = " << k << std::endl << std::endl;

		prep = new Preprocess(base_file, ben_file);
		parti = (blocks > 0) ? (Partition*)new PartitionNR(blocks, *prep) : (Partition*)new Partition(c, *prep);
	}
	else if (dataset == "trevi" || dataset == "p53" || dataset == "mnist" || dataset == "mirflickrr" || dataset == "enron" || dataset == "hn" || dataset == "cifar" || dataset == "word2vec" || dataset == "gloved" || dataset == "deep" || dataset == "imagenet" || dataset == "music100" || dataset == "dbpedia100k" || dataset == "text2image" || dataset == "text2image_2m")
	{
		std::string data_dir = resolve_data_dir(dataset, "/mnt/d/Datasets/" + dataset + "/");
		std::string base_name = dataset;
		if (dataset == "mirflickrr") base_name = "mirflickr";
		std::string base_file = data_dir + base_name + "_base.fvecs";
		std::string query_file = data_dir + base_name + "_query.fvecs";
		std::string ben_file = data_dir + dataset + ".ben";

		k = 100;

		std::cout << "=== " << dataset << " ===" << std::endl;
		std::cout << "Base: " << base_file << std::endl;
		std::cout << "Queries: " << query_file << " (first " << Qnum << ")" << std::endl;
		std::cout << "c = " << c << ", k = " << k << std::endl << std::endl;

		prep = new Preprocess(base_file, ben_file, query_file);
		parti = (blocks > 0) ? (Partition*)new PartitionNR(blocks, *prep) : (Partition*)new Partition(c, *prep);
	}
	else
	{
		std::string argvStr[4];
		argvStr[1] = (dataset + ".data");
		argvStr[2] = (dataset + ".index");
		argvStr[3] = (dataset + ".ben");

		std::cout << "=== NormRank vs FARGO ===" << std::endl;
		std::cout << "Dataset: " << argvStr[1] << std::endl;
		std::cout << "c = " << c << ", k = " << k << std::endl << std::endl;

		const char* ben_env = std::getenv("NR_BEN");
		std::string ben_file = (ben_env && *ben_env)
			? std::string(ben_env) : (data_fold2 + argvStr[3]);
		prep = new Preprocess(data_fold1 + (argvStr[1]), ben_file);
		parti = (blocks > 0) ? (Partition*)new PartitionNR(blocks, *prep) : (Partition*)new Partition(c, *prep);
	}

	// A top-k sensitivity campaign evaluates recall at several k values from
	// the same ranked list, so it can run the search once with k=100.
	const char* k_env = std::getenv("NR_K");
	if (k_env && *k_env) k = std::atoi(k_env);

	const std::vector<int> sweep_ks = ksweep_ks();
	const bool ksweep_on = !sweep_ks.empty();

	std::vector<resOutput> res;

	if (algorithm == "fargo" || algorithm == "both")
		{
			int L = 5, K = 12;
			Parameter param(*prep, L, K, 1);
			mf_alsh::Hash myslsh(*prep, param, index_fold + dataset + ".index",
				*parti, data_fold2 + "MyfunctionXTheta.data");

			std::cout << "\n--- FARGO ---" << std::endl;

			float** qval = (prep->query_data.N > 0) ? prep->query_data.val : nullptr;
			int fqnum = std::min(Qnum, prep->benchmark.N);

			if (ksweep_on) {
				// Budget = k: the candidate budget m equals the requested
				// prefix, and every k is searched with its own k.  The index
				// is built once.  FARGO_KS is set to the single prefix so
				// Alg0 emits the ratio of that prefix.
				std::cout << std::setprecision(9);
				for (size_t si = 0; si < sweep_ks.size(); ++si) {
					const int kk = sweep_ks[si];
					std::string ks_env = std::to_string(kk);
					setenv("FARGO_KS", ks_env.c_str(), 1);
					resOutput r = Alg0_mfalsh(myslsh, c, kk, kk, L, K,
						*prep, fqnum, qval, dataset);
					std::cout << "FARGOSW," << dataset << "," << kk << ","
						<< r.time << "," << r.recall << "," << r.ratio
						<< std::endl;
				}
				unsetenv("FARGO_KS");
			}
			else {
			const char* fargo_ks = std::getenv("FARGO_KS");
			bool topk_campaign = (fargo_ks && *fargo_ks);
			std::vector<int> ms;
			const char* fargo_ms = std::getenv("FARGO_MS");
			if (fargo_ms && *fargo_ms) {
				std::stringstream ss(fargo_ms);
				std::string tok;
				while (std::getline(ss, tok, ','))
					ms.push_back(std::atoi(tok.c_str()));
			}
			else if (topk_campaign)
				ms = { 1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100,
					150, 200, 300, 400, 600, 800, 1000 };
			else
				ms = { 0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000 };
			std::cout << std::setprecision(9);
			for (auto& x : ms) {
				int m = topk_campaign ? x : (x + k);
				resOutput r = Alg0_mfalsh(myslsh, c, m, k, L, K, *prep, fqnum, qval, dataset);
				// candidate verifications per query: perform.cost / num, and
				// res.cost stores perform.cost / (num * N)
				double mean_cand = (double)r.cost * (double)prep->data.N;
				std::cout << "FARGOOUT," << dataset << "," << m << ","
					<< mean_cand << "," << r.time << "," << r.recall << std::endl;
				res.push_back(r);
			}
			}
	}

	if (algorithm == "normrank" || algorithm == "both")
	{
		std::cout << "\n--- NormRank ---" << std::endl;
		std::vector<int> ubs = normrank_ubs();
		int num_queries = std::min(Qnum, prep->benchmark.N);
		const char* reps_env = std::getenv("NR_REPS");
		int reps = (reps_env && *reps_env) ? std::atoi(reps_env) : 1;
		if (reps < 1) reps = 1;

		if (std::getenv("NR_E1_SWEEP")) {
			run_resolution_sweep(dataset, *prep, num_queries, k, c,
				norm_low, ubs, reps);
		}
		else {
			lsh::timer nr_build_timer;
			nr_build_timer.restart();
			normrank::NormRankIndex nr(*prep, *parti, c);
			float build_ms = nr_build_timer.elapsed() * 1000.0f;

			if (std::getenv("NR_BENCH")) {
				const char* tag_env = std::getenv("NR_TAG");
				std::string tag = (tag_env && *tag_env) ? tag_env : "default";
				std::cout << std::setprecision(9);
				std::cout << "NRBUILD," << dataset << "," << tag << ","
					<< nr.g << "," << normrank_avg_bands(nr) << ","
					<< build_ms << "," << prep->data.N << "," << prep->data.dim << ","
					<< k << "," << c << "," << num_queries << std::endl;
				if (ksweep_on)
					run_normrank_ksweep(dataset, tag, nr, *prep,
						num_queries, c, norm_low, sweep_ks, reps);
				else
					run_normrank_benchmark(dataset, tag, nr, *prep,
						num_queries, k, c, norm_low, ubs, reps);
			}
			else {
				for (auto& ub : ubs) {
					auto factory = [&](int j) -> normrank::NormRankQuery {
						return normrank::NormRankQuery(j, c, k, nr, *prep, ub, norm_low);
					};
					run_benchmark<normrank::NormRankQuery>("NormRank", *prep, num_queries, k, 100,
						res, c, 0, 0, factory);
				}
			}
		}
	}

	if (algorithm == "normlsf" || algorithm == "both")
	{
		int M = 30;
		float tau = 0.3f;
		int mode = 0;
		std::cout << "\n--- NormLSF (M=" << M << ", tau=" << tau << ", mode=" << mode << ") ---" << std::endl;
		normlsf::NormLSFIndex nlsf(*prep, *parti, c, M, tau, mode);

		std::vector<int> ubs = { 50, 100, 200, 500, 1000, 2000, 5000, 10000 };
		int num_queries = std::min(Qnum, prep->benchmark.N);
		for (auto& ub : ubs) {
			auto factory = [&](int j) -> normlsf::NormLSFQuery {
				return normlsf::NormLSFQuery(j, c, k, nlsf, *prep, ub);
			};
			run_benchmark<normlsf::NormLSFQuery>("NormLSF", *prep, num_queries, k, 100,
				res, c, M, mode, factory);
		}
	}

	if (algorithm == "cascade")
	{
		std::cout << "\n--- CASCADE ---" << std::endl;
		int cr = 32;
		if (const char* e = std::getenv("CAS_R")) cr = std::atoi(e);
		int cblock = 64;
		if (const char* e = std::getenv("CAS_BLOCK")) cblock = std::atoi(e);
		int citers = 12;
		if (const char* e = std::getenv("CAS_ITERS")) citers = std::atoi(e);
		int csample = 10000;
		if (const char* e = std::getenv("CAS_SAMPLE")) csample = std::atoi(e);

		int num_queries = std::min(Qnum, prep->benchmark.N);

		// A sweep over the profile dimension can reuse the loaded collection;
		// each r rebuilds the basis and the profile but not the data.
		std::vector<int> rs;
		if (const char* e = std::getenv("CAS_RS")) {
			std::stringstream ss(e);
			std::string tok;
			while (std::getline(ss, tok, ','))
				rs.push_back(std::max(1, std::atoi(tok.c_str())));
		}
		if (rs.empty()) rs.push_back(cr);

		std::vector<int> blocks;
		blocks.push_back(cblock);
		if (const char* e = std::getenv("CAS_BLOCKS")) {
			blocks.clear();
			std::stringstream ss(e);
			std::string tok;
			while (std::getline(ss, tok, ','))
				blocks.push_back(std::max(1, std::atoi(tok.c_str())));
		}
		int reps = 1;
		if (const char* e = std::getenv("CAS_REPS")) reps = std::max(1, std::atoi(e));

		std::vector<float> cs;
		if (const char* e = std::getenv("CAS_CS")) {
			std::stringstream ss(e);
			std::string tok;
			while (std::getline(ss, tok, ',')) {
				float v = (float)std::atof(tok.c_str());
				if (v > 0.0f) cs.push_back(v);
			}
		}
		if (cs.empty()) cs = { 1.0f, 0.95f, 0.9f, 0.85f, 0.8f, 0.7f, 0.6f };

		// Per-k diagnostics: recall and distance ratio of the length-k prefix
		// of the returned list, for overall-ratio curves.
		std::vector<int> kks;
		if (const char* e = std::getenv("CAS_KS")) {
			std::stringstream ss(e);
			std::string tok;
			while (std::getline(ss, tok, ','))
				kks.push_back(std::max(1, std::atoi(tok.c_str())));
		}

		for (size_t ri = 0; ri < rs.size(); ++ri)
		{
		cr = rs[ri];
		cascade::CascadeIndex ci(*prep, cr, cblock, citers, csample);
		std::cout << "CSBUILD," << dataset << "," << cr << "," << cblock << ","
			<< prep->data.N << "," << prep->data.dim << std::endl;
		std::cout << "CSMEM," << dataset << "," << cr << "," << ci.qbits << ","
			<< (double)ci.profile_bytes() / ci.N << ","
			<< (double)ci.float_profile_bytes() / ci.N << ","
			<< ci.profile_bytes() << "," << ci.float_profile_bytes() << ","
			<< (size_t)ci.N * sizeof(float) << std::endl;
		std::cout << std::setprecision(9);

		// Audit mode: warm-start the exact two-frontier scan from an external
		// candidate list of k exact-scored objects.  Used to study multi-stage
		// exactification and benchmark ground-truth auditing without changing
		// the index or any other experimental arm.
		const char* audit_env = std::getenv("CAS_AUDIT");
		if (audit_env && *audit_env)
		{
			ci.block = blocks[0];
			const int aq = std::min(Qnum, prep->benchmark.N);
			std::string amode(audit_env);
			if (amode == "gt")
			{
				double st = 0.0, sg = 0.0, sp = 0.0, sb = 0.0;
				long long hits = 0;
				for (int j = 0; j < aq; ++j)
				{
					std::vector<mf_alsh::Res> warm;
					const int nn = std::min(k, prep->benchmark.num);
					for (int g = 0; g < nn; ++g)
						warm.push_back(mf_alsh::Res(
							(int)prep->benchmark.indice[j][g],
							prep->benchmark.innerproduct[j][g]));
					cascade::CascadeQuery q2(j, 1.0f, k, ci, *prep, &warm);
					const int hh = topk_hits(q2.res, prep->benchmark.indice[j], k);
					hits += hh;
					st += q2.time_total; sg += q2.candidates_examined;
					sp += q2.points_scanned; sb += q2.blocks_scanned;
					std::cout << "CSAUDQ," << dataset << ",gt,1," << j << ","
						<< q2.time_total * 1000.0 << "," << q2.candidates_examined
						<< "," << q2.points_scanned << "," << q2.blocks_scanned
						<< "," << hh << std::endl;
				}
				std::cout << "CSAUD," << dataset << ",gt,1,"
					<< (st / aq) * 1000.0 << ","
					<< (double)hits / ((double)aq * k) << ","
					<< sg / aq << "," << sp / aq << "," << sb / aq
					<< "," << aq << std::endl;
			}
			else if (amode == "stage")
			{
				std::vector<float> c1s;
				const char* ce = std::getenv("CAS_AUDIT_CS");
				if (ce && *ce)
				{
					std::stringstream ss(ce);
					std::string tok;
					while (std::getline(ss, tok, ','))
					{
						float v = (float)std::atof(tok.c_str());
						if (v > 0.0f) c1s.push_back(v);
					}
				}
				if (c1s.empty()) c1s.push_back(1.05f);
				for (size_t ci1 = 0; ci1 < c1s.size(); ++ci1)
				{
					const float c1 = c1s[ci1];
					double st1 = 0.0, st2 = 0.0, sg1 = 0.0, sg2 = 0.0;
					double sp1 = 0.0, sp2 = 0.0;
					long long h1 = 0, h2 = 0;
					for (int j = 0; j < aq; ++j)
					{
						cascade::CascadeQuery q1(j, c1, k, ci, *prep);
						std::vector<mf_alsh::Res> warm = q1.res;
						cascade::CascadeQuery q2(j, 1.0f, k, ci, *prep, &warm);
						const int hh1 = topk_hits(q1.res, prep->benchmark.indice[j], k);
						const int hh2 = topk_hits(q2.res, prep->benchmark.indice[j], k);
						h1 += hh1; h2 += hh2;
						st1 += q1.time_total; st2 += q2.time_total;
						sg1 += q1.candidates_examined; sg2 += q2.candidates_examined;
						sp1 += q1.points_scanned; sp2 += q2.points_scanned;
						std::cout << "CSAUDQ," << dataset << ",stage," << c1 << "," << j << ","
							<< q1.time_total * 1000.0 << "," << q2.time_total * 1000.0
							<< "," << q1.candidates_examined << "," << q2.candidates_examined
							<< "," << q1.points_scanned << "," << q2.points_scanned
							<< "," << hh1 << "," << hh2 << std::endl;
					}
					std::cout << "CSAUD," << dataset << ",stage," << c1 << ","
						<< (st1 / aq) * 1000.0 << "," << (st2 / aq) * 1000.0 << ","
						<< ((st1 + st2) / aq) * 1000.0 << ","
						<< sg1 / aq << "," << sg2 / aq << ","
						<< sp1 / aq << "," << sp2 / aq << ","
						<< (double)h1 / ((double)aq * k) << ","
						<< (double)h2 / ((double)aq * k) << "," << aq << std::endl;
				}
			}
			continue;
		}

		for (size_t bi = 0; bi < blocks.size(); ++bi)
		{
		ci.block = blocks[bi];
		for (size_t ai = 0; ai < cs.size(); ++ai) {
			float cav = cs[ai];

			if (ksweep_on) {
				// Budget = k: the cascade returns k results and the query is
				// rebuilt with that k, so both the heap size and the scan
				// work vary with k.  The index and the profile are shared.
				for (size_t si = 0; si < sweep_ks.size(); ++si) {
					const int kk = sweep_ks[si];
					double time_sum = 0.0;
					double ratio_sum = 0.0;
					long long hits = 0;
					long long nq = 0;
					for (int rep = 0; rep < reps; ++rep) {
						for (int j = 0; j < num_queries; j++) {
							cascade::CascadeQuery query(j, cav, kk, ci, *prep);
							time_sum += query.time_total;
							hits += topk_hits(query.res,
								prep->benchmark.indice[query.flag], kk);
							const int m = std::min(kk, (int)query.res.size());
							double rr = 0.0;
							for (int g = 0; g < m; ++g)
								rr += (double)query.res[g].inp /
									std::max((double)prep->benchmark.innerproduct[query.flag][g], 1e-12);
							ratio_sum += rr / (double)kk;
							++nq;
						}
					}
					std::cout << "CSKSW," << dataset << "," << cav << "," << kk << ","
						<< (time_sum / (double)nq) * 1000.0 << ","
						<< (double)hits / ((double)nq * kk) << ","
						<< ratio_sum / (double)nq << std::endl;
				}
				continue;
			}

			Performance<cascade::CascadeQuery> perform;
			long long ips = 0, scan = 0, blk = 0;
			float time_sum = 0.0f;
			std::vector<double> kratio(kks.size(), 0.0);
			std::vector<long long> khits(kks.size(), 0);
			for (int rep = 0; rep < reps; ++rep) {
			for (int j = 0; j < num_queries; j++) {
				cascade::CascadeQuery query(j, cav, k, ci, *prep);
				perform.update(query, *prep);
				time_sum += query.time_total;
				ips += query.candidates_examined;
				scan += query.points_scanned;
				blk += query.blocks_scanned;
				if (rep == 0) {
					for (size_t qi = 0; qi < kks.size(); ++qi) {
						const int kk = kks[qi];
						const int m = std::min(kk, (int)query.res.size());
						double rs = 0.0;
						int hit = 0;
						for (int g = 0; g < m; ++g) {
							double gt = (double)prep->benchmark.innerproduct[j][g];
							rs += (double)query.res[g].inp / std::max(gt, 1e-12);
							for (int g2 = 0; g2 < kk && g2 < prep->benchmark.num; ++g2)
								if (query.res[g].id == (int)prep->benchmark.indice[j][g2]) { hit++; break; }
						}
						kratio[qi] += rs / kk;
						khits[qi] += hit;
					}
				}
				if (rep == 0 && std::getenv("CAS_DEBUG")) {
					float tret = query.res.empty() ? 0.0f : query.res.back().inp;
					for (int g = 0; g < k && g < prep->benchmark.num; ++g) {
						int gid = (int)prep->benchmark.indice[j][g];
						bool found = false;
						for (size_t z2 = 0; z2 < query.res.size(); ++z2)
							if (query.res[z2].id == gid) { found = true; break; }
						if (!found) {
							std::cout << "MISS q" << j << " rank" << g
								<< " gid=" << gid
								<< " gt=" << prep->benchmark.innerproduct[j][g]
								<< " T=" << tret << std::endl;
							const float* qd = (j < prep->query_data.N && prep->query_data.val)
								? prep->query_data.val[j] : prep->data.val[j];
							std::vector<double> zz(ci.r, 0.0);
							double zn2 = 0.0, qn2 = 0.0;
							for (int c = 0; c < ci.r; ++c) {
								double a = 0.0;
								for (int i2 = 0; i2 < ci.dim; ++i2)
									a += (double)ci.P[(size_t)c * ci.dim + i2] * (double)qd[i2];
								zz[c] = a; zn2 += a * a;
							}
							for (int i2 = 0; i2 < ci.dim; ++i2) qn2 += (double)qd[i2] * qd[i2];
							double qp = std::sqrt(std::max(qn2 - zn2, 0.0));
							for (int p2 = 0; p2 < ci.N; ++p2)
								if (ci.pid[p2] == gid) {
									double zd = 0.0;
									for (int c = 0; c < ci.r; ++c)
										zd += zz[c] * (double)ci.Yt[(size_t)c * ci.N + p2];
									double u2 = zd + qp * (double)ci.rho[p2];
									std::cout << "  IV pos=" << p2 << " U=" << u2
										<< " zdot=" << zd << " qper=" << qp
										<< " rho=" << ci.rho[p2]
										<< " nrm=" << ci.nrm[p2]
										<< " normbound=" << std::sqrt(qn2) * ci.nrm[p2]
										<< std::endl;
								}
						}
					}
				}
			}
			}
			float mean_time = time_sum / (float)(reps * num_queries);
			float recall = ((float)perform.NN_num) / (perform.num * k);
			float ratio = ((float)perform.ratio) / perform.res_num;
			double mq = (double)perform.num;
			std::cout << "CSOUT," << dataset << "," << cr << "," << blocks[bi] << ","
				<< cav << "," << mean_time * 1000 << "," << recall << "," << ratio << ","
				<< (double)ips / mq << "," << (double)scan / mq << ","
				<< (double)blk / mq << "," << prep->data.N << std::endl;

			if (!kks.empty() && bi == 0) {
				for (size_t qi = 0; qi < kks.size(); ++qi) {
					const int kk = kks[qi];
					double rec = (double)khits[qi] / ((double)num_queries * kk);
					double rat = kratio[qi] / (double)num_queries;
					std::cout << "CSK," << dataset << "," << cav << "," << kk << ","
						<< rec << "," << rat << "," << mean_time * 1000 << std::endl;
				}
			}

			// Profile-geometry diagnostics on the exact arm only: the angle of
			// the query to the subspace and the frontier's profile angles.
			if (std::getenv("CAS_ANGLE") && cav <= 1.0f && bi == 0 && ai == 0) {
				for (int j = 0; j < num_queries; j++) {
					cascade::CascadeQuery q(j, 1.0f, k, ci, *prep);
					std::cout << "CSANGLE," << dataset << "," << j << ","
						<< q.stat_beta << "," << q.stat_alpha << ","
						<< q.stat_urat << "," << q.stat_front << ","
						<< q.candidates_examined << "," << q.points_scanned << ","
						<< q.blocks_scanned << std::endl;
				}
			}
		}
		}
		}
	}

	if (algorithm != "cascade")
		saveAndShow(c, k, dataset, res);

	// PartitionNR is a separate type (not derived from Partition); the
	// harness stores it behind a Partition* for the shared field layout.
	// Delete it through its own type so the correct destructor runs.
	if (blocks > 0) delete reinterpret_cast<PartitionNR*>(parti);
	else delete parti;
	delete prep;
	return 0;
}
