#include "Preprocess.h"
#include "basis.h"
#include <fstream>
#include <assert.h>
#include <random>
#include <iostream>
#include <fstream>
#include <map>
#include <ctime>
#include <sstream>
#include <numeric>
#include <algorithm>
#include <cstdint>

#define CANDIDATES 100
#define E 2.718281746
#define PI 3.1415926
#define MAXSIZE 40960

#define min(a,b)            (((a) < (b)) ? (a) : (b))

size_t g_row_limit = 0;

Preprocess::Preprocess(const std::string& path, const std::string& ben_file_,
	const std::string& query_file_)
{
	lsh::timer timer;
	std::cout << "LOADING DATA..." << std::endl;
	timer.restart();
	load_data(path, data);
	std::cout << "LOADING TIME: " << timer.elapsed() << "s." << std::endl << std::endl;
	cal_SquareLen();

	data_file = path;
	ben_file = ben_file_;

	if (!query_file_.empty()) {
		std::cout << "LOADING QUERIES..." << std::endl;
		timer.restart();
		load_data(query_file_, query_data);
		std::cout << "LOADING TIME: " << timer.elapsed() << "s." << std::endl << std::endl;
	}

	ben_create();
}

void Preprocess::load_fvecs(const std::string& path, Data& d)
{
	std::ifstream in(path.c_str(), std::ios::binary);
	if (!in) {
		printf("Fail to open fvecs file: %s\n", path.c_str());
		exit(-1);
	}

	in.seekg(0, std::ios::end);
	size_t file_size = (size_t)in.tellg();
	in.seekg(0, std::ios::beg);

	// Read first dim to determine vector size
	int first_dim;
	in.read((char*)&first_dim, sizeof(int));
	size_t vec_bytes = sizeof(int) + (size_t)first_dim * sizeof(float);
	d.N = (int)(file_size / vec_bytes);
	if (g_row_limit && (size_t)d.N > g_row_limit) d.N = (int)g_row_limit;
	d.dim = first_dim;

	d.individually_allocated = true;
	d.val = new float* [d.N];
	in.seekg(0, std::ios::beg);
	for (int i = 0; i < d.N; ++i) {
		int vdim;
		in.read((char*)&vdim, sizeof(int));
		if (vdim != d.dim) {
			printf("ERROR: inconsistent dimension at vector %d (expected %d, got %d)\n",
				i, d.dim, vdim);
			exit(-1);
		}
		d.val[i] = new float[d.dim];
		in.read((char*)d.val[i], sizeof(float) * d.dim);
	}

	std::cout << "Load fvecs: " << path << "\n";
	std::cout << "N=    " << d.N << "\n";
	std::cout << "dim=  " << d.dim << "\n\n";

	in.close();
}

void Preprocess::load_fvecs_tiny80m(const std::string& path, Data& d)
{
	std::ifstream in(path.c_str(), std::ios::binary);
	if (!in) {
		printf("Fail to open tiny80M file: %s\n", path.c_str());
		exit(-1);
	}
	// First vector: standard fvecs dim=150 (4 + 150*4 = 604 bytes)
	int first_dim;
	in.read((char*)&first_dim, sizeof(int));
	assert(first_dim == 150);
	d.dim = first_dim;

	// Second vector: dim=1 sentinel (8 bytes), skip it
	int sentinel_dim;
	in.read((char*)&sentinel_dim, sizeof(int));
	float sentinel_val;
	in.read((char*)&sentinel_val, sizeof(float));

	// Remaining: raw float data (no leading dim)
	in.seekg(0, std::ios::end);
	size_t file_size = (size_t)in.tellg();
	size_t raw_bytes = file_size - 612;
	d.N = (int)(raw_bytes / (sizeof(float) * d.dim));
	in.seekg(612, std::ios::beg);

	d.individually_allocated = false;
	d.flat_data = new float[(size_t)d.N * d.dim];
	d.val = new float* [d.N];
	for (int i = 0; i < d.N; i++) {
		d.val[i] = d.flat_data + (size_t)i * d.dim;
		in.read((char*)d.val[i], sizeof(float) * d.dim);
	}
	std::cout << "Load tiny80M: " << path << "\nN=    " << d.N << "\ndim=  " << d.dim << "\n\n";
	in.close();
}

void Preprocess::load_fbin(const std::string& path, Data& d)
{
	std::ifstream in(path.c_str(), std::ios::binary);
	if (!in) {
		printf("Fail to open fbin file: %s\n", path.c_str());
		exit(-1);
	}
	int n, dim;
	in.read((char*)&n, sizeof(int));
	in.read((char*)&dim, sizeof(int));
	if (g_row_limit && (size_t)n > g_row_limit) n = (int)g_row_limit;
	d.N = n;
	d.dim = dim;
	d.individually_allocated = false;
	d.flat_data = new float[(size_t)n * dim];
	d.val = new float* [n];
	for (int i = 0; i < n; i++) {
		d.val[i] = d.flat_data + (size_t)i * dim;
		in.read((char*)d.val[i], sizeof(float) * dim);
	}
	std::cout << "Load fbin: " << path << "\nN=    " << n << "\ndim=  " << dim << "\n\n";
	in.close();
}

void Preprocess::load_u8bin(const std::string& path, Data& d)
{
	std::ifstream in(path.c_str(), std::ios::binary);
	if (!in) {
		printf("Fail to open u8bin file: %s\n", path.c_str());
		exit(-1);
	}
	int n, dim;
	in.read((char*)&n, sizeof(int));
	in.read((char*)&dim, sizeof(int));
	// Some converted BIGANN files keep the parent collection's row count in
	// the header after truncation.  Trust the file size when it is smaller.
	in.seekg(0, std::ios::end);
	size_t file_bytes = (size_t)in.tellg();
	in.seekg(8, std::ios::beg);
	if (dim > 0 && file_bytes >= 8) {
		size_t actual = (file_bytes - 8) / ((size_t)dim);
		if (actual < (size_t)n) {
			std::cout << "u8bin header says N=" << n
				<< ", file has " << actual << " rows; using file size\n";
			n = (int)actual;
		}
	}
	if (g_row_limit && (size_t)n > g_row_limit) n = (int)g_row_limit;
	d.N = n;
	d.dim = dim;

	d.individually_allocated = false;
	d.flat_data = new float[(size_t)n * dim];
	d.val = new float* [n];
	for (int i = 0; i < n; i++) {
		d.val[i] = d.flat_data + (size_t)i * dim;
	}
	// Stream uint8 data directly into float buffer (1GB chunk at a time)
	size_t total_bytes = (size_t)n * dim;
	size_t buf_chunk = (size_t)1 << 30;
	uint8_t* chunk_buf = new uint8_t[buf_chunk];
	size_t flat_offset = 0;
	while (flat_offset < total_bytes) {
		size_t to_read = (total_bytes - flat_offset < buf_chunk) ? (total_bytes - flat_offset) : buf_chunk;
		in.read((char*)chunk_buf, (std::streamsize)to_read);
		size_t got = (size_t)in.gcount();
		for (size_t k = 0; k < got; k++)
			d.flat_data[flat_offset + k] = (float)chunk_buf[k];
		flat_offset += got;
		if (got < to_read) { in.clear(); break; }
	}
	delete[] chunk_buf;
	in.close();

	std::cout << "Load u8bin: " << path << "\nN=    " << n << "\ndim=  " << dim << "\n\n";
}

void Preprocess::load_ivecs(const std::string& path)
{
	std::ifstream in(path.c_str(), std::ios::binary);
	if (!in) {
		printf("Fail to open ivecs file: %s\n", path.c_str());
		exit(-1);
	}

	in.seekg(0, std::ios::end);
	size_t file_size = (size_t)in.tellg();
	in.seekg(0, std::ios::beg);

	// Read first entry to determine k
	int first_k;
	in.read((char*)&first_k, sizeof(int));
	size_t entry_bytes = sizeof(int) + (size_t)first_k * sizeof(int);
	int N = (int)(file_size / entry_bytes);

	benchmark.N = N;
	benchmark.num = first_k;
	benchmark.indice = new int* [N];
	benchmark.innerproduct = new float* [N];

	in.seekg(0, std::ios::beg);
	for (int j = 0; j < N; ++j) {
		int k;
		in.read((char*)&k, sizeof(int));
		if (k != first_k) {
			printf("ERROR: inconsistent k at query %d\n", j);
			exit(-1);
		}
		benchmark.indice[j] = new int[k];
		benchmark.innerproduct[j] = new float[k];
		for (int i = 0; i < k; ++i) {
			int idx;
			in.read((char*)&idx, sizeof(int));
			benchmark.indice[j][i] = idx;
			// Compute actual inner product for ground truth values
			if (query_data.N > 0 && j < query_data.N) {
				benchmark.innerproduct[j][i] =
					cal_inner_product(query_data.val[j], data.val[idx], data.dim);
			}
			else {
				benchmark.innerproduct[j][i] =
					cal_inner_product(data.val[j], data.val[idx], data.dim);
			}
		}
	}

	std::cout << "Load ivecs: " << path << "\n";
	std::cout << "N=    " << benchmark.N << "\n";
	std::cout << "num=  " << benchmark.num << "\n\n";

	in.close();
}

void Preprocess::load_data(const std::string& path, Data& d)
{
	std::string ext = path.substr(path.find_last_of('.'));
	if (ext == ".fbin") { load_fbin(path, d); return; }
	if (ext == ".u8bin") { load_u8bin(path, d); return; }
	if (ext == ".fvecs") {
		if (path.find("tiny80M") != std::string::npos)
			load_fvecs_tiny80m(path, d);
		else
			load_fvecs(path, d);
		return;
	}

	std::string file = path + "_new";
	std::ifstream in(file.c_str(), std::ios::binary);
	if (!in) {
		printf("Fail to open the file!\n");
		exit(-1);
	}

	unsigned int header[3] = {};
	assert(sizeof header == 3 * 4);
	in.read((char*)header, sizeof(header));
	assert(header[1] != 0);
	d.N = header[1];
	d.dim = header[2];

	d.individually_allocated = true;
	d.val = new float* [d.N];
	for (int i = 0; i < d.N; ++i) {
		d.val[i] = new float[d.dim];
		in.read((char*)d.val[i], sizeof(float) * header[2]);
	}

	std::cout << "Load from new file: " << file << "\n";
	std::cout << "N=    " << d.N << "\n";
	std::cout << "dim=  " << d.dim << "\n\n";

	in.close();
}

void Preprocess::cal_SquareLen()
{
	SquareLen = new float[data.N];
	for (int i = 0; i < data.N; ++i) {
		SquareLen[i] = cal_inner_product(data.val[i], data.val[i], data.dim);
	}

	MaxLen = *std::max_element(SquareLen, SquareLen + data.N);
}

typedef struct Tuple
{
	int id;
	float inp;
	bool operator < (const Tuple& rhs) {
		return inp < rhs.inp;
	}
}Tuple;
bool comp(const Tuple& a, const Tuple& b)
{
	return a.inp > b.inp;
}

void Preprocess::ben_make()
{
	benchmark.indice = new int* [benchmark.N];
	benchmark.innerproduct = new float* [benchmark.N];
	for (int j = 0; j < benchmark.N; j++){
		benchmark.indice[j] = new int[benchmark.num];
		benchmark.innerproduct[j] = new float[benchmark.num];
	}

	Tuple a;

	lsh::progress_display pd(benchmark.N);
	for (int j = 0; j < benchmark.N; j++)
	{
		float* q = (query_data.val && j < query_data.N) ? query_data.val[j] : data.val[j];
		std::vector<Tuple> dists;
		dists.clear();
		for (int i = 0; i < data.N; i++)
		{
			a.id = i;
			a.inp = cal_inner_product(data.val[i], q, data.dim);
			dists.push_back(a);
		}

		sort(dists.begin(), dists.end(), comp);
		for (int i = 0; i < benchmark.num; i++)
		{
			benchmark.indice[j][i] = (int)dists[i].id;
			benchmark.innerproduct[j][i] = dists[i].inp;
		}
		++pd;
	}

}



void Preprocess::ben_save()
{
	std::ofstream out(ben_file.c_str(), std::ios::binary);
	out.write((char*)&benchmark.N, sizeof(int));
	out.write((char*)&benchmark.num, sizeof(int));

	for (int j = 0; j < benchmark.N; j++) {
		out.write((char*)&benchmark.indice[j][0], sizeof(int) * benchmark.num);
	}

	for (int j = 0; j < benchmark.N; j++) {
		out.write((char*)&benchmark.innerproduct[j][0], sizeof(float) * benchmark.num);
	}

	out.close();
}

void Preprocess::ben_load()
{
	std::ifstream in(ben_file.c_str(), std::ios::binary);
	in.read((char*)&benchmark.N, sizeof(int));
	in.read((char*)&benchmark.num, sizeof(int));

	benchmark.indice = new int* [benchmark.N];
	benchmark.innerproduct = new float* [benchmark.N];
	for (int j = 0; j < benchmark.N; j++) {
		benchmark.indice[j] = new int[benchmark.num];
		in.read((char*)&benchmark.indice[j][0], sizeof(int) * benchmark.num);
	}

	for (int j = 0; j < benchmark.N; j++) {
		benchmark.innerproduct[j] = new float[benchmark.num];
		in.read((char*)&benchmark.innerproduct[j][0], sizeof(float) * benchmark.num);
	}
	in.close();
}

void Preprocess::ben_create()
{
	// Detect .ivecs ground truth
	if (ben_file.size() >= 6 && ben_file.substr(ben_file.size() - 6) == ".ivecs") {
		std::cout << "LOADING IVECS BENCHMARK..." << std::endl;
		lsh::timer timer;
		timer.restart();
		load_ivecs(ben_file);
		std::cout << "LOADING TIME: " << timer.elapsed() << "s." << std::endl << std::endl;
		return;
	}

	int a_test = data.N + 1;
	lsh::timer timer;
	if (!ben_file.empty()) {
		std::ifstream in(ben_file.c_str(), std::ios::binary);
		if (in) {
			in.read((char*)&a_test, sizeof(int));
			in.close();
		}
	}
	if (a_test > 0 && a_test <= data.N)
	{
		std::cout << "LOADING BENMARK..." << std::endl;
		timer.restart();
		ben_load();
		std::cout << "LOADING TIME: " << timer.elapsed() << "s." << std::endl << std::endl;
	}
	else
	{
		int num_queries = (query_data.N > 0 && query_data.N < 100) ? query_data.N : 100;
		benchmark.N = num_queries;
		benchmark.num = 100;
		std::cout << "MAKING BENMARK (" << benchmark.N << " queries x " << benchmark.num << " neighbors)..." << std::endl;
		timer.restart();
		ben_make();
		std::cout << "MAKING TIME: " << timer.elapsed() << "s." << std::endl << std::endl;

		if (!ben_file.empty()) {
			std::cout << "SAVING BENMARK..." << std::endl;
			timer.restart();
			ben_save();
			std::cout << "SAVING TIME: " << timer.elapsed() << "s." << std::endl << std::endl;
		}
	}
}

Preprocess::~Preprocess()
{
	if (query_data.val) {
		if (query_data.flat_data) { delete[] query_data.flat_data; delete[] query_data.val; }
		else clear_2d_array(query_data.val, query_data.N);
	}
	if (data.flat_data) { delete[] data.flat_data; delete[] data.val; }
	else clear_2d_array(data.val, data.N);
	delete[] data.u8_data;
	clear_2d_array(benchmark.indice, benchmark.N);
	clear_2d_array(benchmark.innerproduct, benchmark.N);
	delete[] SquareLen;
}

Partition::Partition(float c_, float c0_, Preprocess& prep)
{
	ratio = (pow(c0_, 4.0f) - 1) / (pow(c0_, 4.0f) - c_);
	MakeChunks(prep);
}

Partition::Partition(float c_, Preprocess& prep)
{
	ratio = 0.95;
	float c0_ = 1.5f;
	
	MakeChunks(prep);
}



void Partition::MakeChunks(Preprocess& prep)
{
	distpairs.clear();
	std::vector<int> bucket;
	Dist_id pair;
	int N_ = prep.data.N;
	int n;
	for (int j = 0; j < N_; j++)
	{
		pair.id = j;
		pair.dist = prep.SquareLen[j];
		distpairs.push_back(pair);
	}
	std::sort(distpairs.begin(), distpairs.end());

	num_chunk = 0;
	chunks.resize(N_);
	int j = 0;
	while (j < N_)
	{
		float M = distpairs[j].dist / ratio;
		n = 0;
		bucket.clear();
		while (j < N_)
		{
			if ((distpairs[j].dist > M || n >= MAXSIZE)) {
				break;
			}

			chunks[distpairs[j].id] = num_chunk;
			bucket.push_back(distpairs[j].id);
			j++;
			n++;
		}
		nums.push_back(n);
		MaxLen.push_back(distpairs[(size_t)j - 1].dist);
		EachParti.push_back(bucket);
		bucket.clear();
		num_chunk++;
	}

	display();
}

void Partition::display()
{
	std::vector<int> n_(num_chunk, 0);
	int N_ = std::accumulate(nums.begin(), nums.end(), 0);
	for (int j = 0; j < N_; j++)
	{
		n_[chunks[j]]++;
	}
	bool f1 = false, f2 = false;
	for (int j = 0; j < num_chunk; j++)
	{
		if (n_[j] != nums[j]) {
			f1 = true;
			break;
		}
	}

	std::cout << "This is the result of partition:"
		<< "\n Blocks       =" << num_chunk
		<< "\n ratio_       =" << sqrt(ratio)
		<< "\n n_pts_       =" << N_ << std::endl;
}

Partition::~Partition()
{}

PartitionNR::PartitionNR(int m_, Preprocess& prep)
{
	num_chunk = m_;
	MakeChunks(prep);
}



void PartitionNR::MakeChunks(Preprocess& prep)
{
	std::vector<Dist_id> distpairs;
	std::vector<int> bucket;
	Dist_id pair;
	int N_ = prep.data.N;
	int n;
	int max_size_ = N_ / num_chunk + 1;
	for (int j = 0; j < N_; j++)
	{
		pair.id = j;
		pair.dist = prep.SquareLen[j];
		distpairs.push_back(pair);
	}
	std::sort(distpairs.begin(), distpairs.end());

	num_chunk = 0;
	chunks.resize(N_);
	int j = 0;
	while (j < N_)
	{
		n = 0;
		bucket.clear();
		while (j < N_)
		{
			if ((n >= max_size_)) {
				break;
			}

			chunks[distpairs[j].id] = num_chunk;
			bucket.push_back(distpairs[j].id);
			j++;
			n++;
		}
		nums.push_back(n);
		MaxLen.push_back(distpairs[j - 1].dist);
		EachParti.push_back(bucket);
		bucket.clear();
		num_chunk++;
	}

	display();
}

void PartitionNR::display()
{
	std::vector<int> n_(num_chunk, 0);
	int N_ = std::accumulate(nums.begin(), nums.end(), 0);
	for (int j = 0; j < N_; j++)
	{
		n_[chunks[j]]++;
	}
	bool f1 = false, f2 = false;
	for (int j = 0; j < num_chunk; j++)
	{
		if (n_[j] != nums[j]) {
			f1 = true;
			break;
		}
	}


	std::cout << "This is the result of partition:"
		<< "\n Blocks       =" << num_chunk
		<< "\n ratio_       =" << sqrt(ratio)
		<< "\n n_pts_       =" << N_ << "\n";
}

PartitionNR::~PartitionNR()
{}

Parameter::Parameter(Preprocess& prep, int L_, int K_, int M_)
{
	N = prep.data.N;
	dim = prep.data.dim;
	L = L_;
	K = K_;
	S = L * K;
	MaxSize = 3;
	KeyLen = 1;
}

Parameter::Parameter(Preprocess& prep, int L_, int K_, int M_, float U_)
{
	N = prep.data.N;
	dim = prep.data.dim;
	M = M_;
	L = L_;
	K = K_;
	S = L * K;
	U = U_;
}

Parameter::Parameter(Preprocess& prep, int L_, int K_, int M_, float U_,float W_)
{
	N = prep.data.N;
	dim = prep.data.dim;
	L = L_;
	K = K_;
	S = L * K;
	U = U_;
	W = W_;
}

Parameter::Parameter(Preprocess& prep, float c_, float S0)
{

	N = prep.data.N;
	dim = prep.data.dim;
	assert(c_ * S0 < 1);
	double pi = atan(1) * 4;
	double p1 = 1 - acos(S0) / pi;
	double p2 = 1 - acos(c_ * S0) / pi;
	K = (int)floor(log(N) / log(1 / p2)) + 1;
	double rho = log(p1) / log(p2);
	L = (int)floor(pow((double)N, rho)) + 1;
	S = L * K;

	
}

inline float normal_pdf0(			// pdf of Guassian(mean, std)
	float x,							// variable
	float u,							// mean
	float sigma)						// standard error
{
	float ret = exp(-(x - u) * (x - u) / (2.0f * sigma * sigma));
	ret /= sigma * sqrt(2.0f * PI);
	return ret;
}

float new_cdf0(						// cdf of N(0, 1) in range [-x, x]
	float x,							// integral border
	float step)							// step increment
{
	float result = 0.0f;
	for (float i = -x; i <= x; i += step) {
		result += step * normal_pdf0(i, 0.0f, 1.0f);
	}
	return result;
}

inline float calc_p0(			// calc probability
	float x)							// x = w / (2.0 * r)
{
	return new_cdf0(x, 0.001f);		// cdf of [-x, x]
}

Parameter::Parameter(Preprocess& prep, float c_)
{
	K = 0;
	L = 0;
	N = prep.data.N;
	dim = prep.data.dim;

	KeyLen = -1;
	MaxSize = -1;
	float w_ = sqrt((8.0f * c_ * c_ * log(c_)) / (c_ * c_ - 1.0f));

	float beta_;
	float delta_;
	float p1_;
	float p2_;
	float para1;
	float para2;
	float para3;
	float eta;
	float alpha_;
	float m, l;

	int n_pts_ = MAXSIZE;
	beta_ = (float)CANDIDATES / n_pts_;
	delta_ = 1.0f / E;

	p1_ = calc_p0(w_ / 2.0f);
	p2_ = calc_p0(w_ / (2.0f * c_));

	para1 = sqrt(log(2.0f / beta_));
	para2 = sqrt(log(1.0f / delta_));
	para3 = 2.0f * (p1_ - p2_) * (p1_ - p2_);
	eta = para1 / para2;

	alpha_ = (eta * p1_ + p2_) / (1.0f + eta);
	m = (para1 + para2) * (para1 + para2) / para3;
	this->S = (int)ceil(m);
	M = 1;
	W = 1;
}


bool Parameter::operator = (const Parameter& rhs)
{
	bool flag = 1;
	flag *= (L == rhs.L);
	flag *= (K = rhs.K);
	return flag;
}

Parameter::~Parameter()
{}