#pragma once
#include "Preprocess.h"
#include "mf_alsh.h"
#include <vector>
#include <queue>
#include <cmath>
#include <cfloat>

namespace cascade
{
	// CASCADE: certified profile intervals on a data-dependent subspace.
	//
	// For every object i, with an orthonormal basis P (d x r):
	//     y_i = P^T x_i,  rho_i = ||x_i - P y_i||
	// For a query q:
	//     z = P^T q,      q_perp = ||q - P z||
	//     L_i = z.y_i - q_perp rho_i <= q.x_i <= z.y_i + q_perp rho_i = U_i
	// and U_i <= ||q|| ||x_i|| pointwise, so the gate {U_i >= T} is a subset of
	// the norm prefix {||q|| ||x_i|| >= T}.
	//
	// Objects are stored in decreasing-norm order.  A query expands contiguous
	// blocks of that order lazily, keeps the gate scores U_i in a max-heap and
	// verifies exact inner products in decreasing U_i.  The scan stops when the
	// largest remaining upper bound is below the current threshold.
	class CascadeIndex
	{
	public:
		int N;
		int dim;
		int r;
		int qbits = 0;             // 0 = float profile; 4, 8 or 16 bits per entry
		float** data;
		int block;
		std::vector<float> P;      // r x dim, row major
		std::vector<float> Yt;     // r x N, column-major over norm-descending order
		std::vector<float> flat;   // N x dim, rows in norm-descending order
		std::vector<float> rho;    // N, norm-descending order
		std::vector<float> nrm;    // N, norm-descending order
		std::vector<int> pid;      // N, original point ids
		std::vector<int> pos_of_id; // N, original id -> norm-order position
		// Quantized profile storage (sound interval with an explicit error
		// half-width).  For qbits==4 codes are packed two per byte.
		std::vector<float> ymin, ystep;
		std::vector<uint8_t> Yq8;
		std::vector<uint16_t> Yq16;
		std::vector<uint8_t> rhoq8;
		std::vector<uint16_t> rhoq16;
		float rhomin = 0.0f, rhostep = 0.0f;

		CascadeIndex(Preprocess& prep, int r_, int block_ = 1024,
			int iters = 12, int sample = 10000);
		void build_basis(Preprocess& prep, int iters, int sample);
		void project_all(Preprocess& prep);
		void quantize_profiles();
		float get_y(int c, int p) const;
		float get_rho(int p) const;
		size_t profile_bytes() const;
		size_t float_profile_bytes() const;
	};

	class CascadeQuery
	{
	public:
		int flag;
		int k;
		int UB;
		float c;
		float* query_point;
		std::vector<mf_alsh::Res> res;
		long long candidates_examined;   // exact inner products
		long long points_scanned;        // objects whose interval was evaluated
		long long blocks_scanned;
		float time_total;
		float time_sift;
		float time_verify;
		float time_probe;
		// Diagnostics filled only when CAS_ANGLE is set.
		float stat_beta;   // angle of the query to the subspace, degrees
		float stat_alpha;  // median angle of the expanded frontier, degrees
		float stat_urat;   // mean U_i / (||q|| ||x_i||) on the frontier
		int stat_front;    // number of expanded objects
		int cost;
		std::vector<int> costs;
		const std::vector<mf_alsh::Res>* warm_init;

		CascadeQuery(int id, float c_, int k_, CascadeIndex& index, Preprocess& prep,
			const std::vector<mf_alsh::Res>* warm = nullptr);
		void search(CascadeIndex& index, Preprocess& prep);
		~CascadeQuery() {}
	};
}
