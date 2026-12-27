#pragma once
#include <cstdint>

struct Data
{
	int dim;
	int N;
	float** val;
	uint8_t* u8_data;
	float* flat_data;
	bool individually_allocated;

	Data() : dim(0), N(0), val(nullptr), u8_data(nullptr), flat_data(nullptr), individually_allocated(true) {}
};

struct Ben
{
	int N;
	int num;
	int** indice;
	float** innerproduct;
};

struct HashParam
{
	// the value of a in S hash functions
	float** rndAs1;
	// the value of a in S hash functions
	float** rndAs2;
};

