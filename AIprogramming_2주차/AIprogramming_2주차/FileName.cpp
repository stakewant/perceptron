#include <iostream>
#include <stdlib.h>
#include <time.h>

#define NUM_INPUT_NODE 2
#define NUM_DATA_SET 4

#define LEARNING_RATE 0.01
#define MAX_EPOCH	1000000

void initw(double w[NUM_INPUT_NODE + 1]);
int getdata(double e[][NUM_INPUT_NODE + 1], double desired[NUM_DATA_SET]);
double forward(double input[NUM_INPUT_NODE + 1], double weight[NUM_INPUT_NODE]);
double ActivationFunction(double sum);
void neural_forward(double input[][NUM_INPUT_NODE + 1], double weight[NUM_INPUT_NODE], int n_of_set, double output[NUM_DATA_SET]);
double neural_learning(double input[][NUM_INPUT_NODE + 1], double weight[NUM_INPUT_NODE], int n_of_set, double dout[NUM_DATA_SET]);

int main()
{
	double x[NUM_DATA_SET][NUM_INPUT_NODE + 1]; // 입력값의 개수 + 바이어스
	double w[NUM_INPUT_NODE + 1]; // 가중치 + 바이어스가중치
	double desired[NUM_DATA_SET];
	double output[NUM_DATA_SET]; // 출력값
	int n_of_set = 0;

	double err;
	//가중치 초기화
	initw(w);

	//입력데이터 읽어들이기
	n_of_set = getdata(x, desired);

	neural_forward(x, w, n_of_set, output);
	for (int set = 0; set < n_of_set; set++)
	{
		printf("set: %d ", set);
		for (int i = 1; i <= NUM_INPUT_NODE; i++)
		{
			printf(" %lf ", x[set][i]);
		}
		printf("= %lf\n", output[set]);
	}

	//학습
	printf("\n--------------------------학습 시작----------------------------\n\n");

	for (int epoch = 0; epoch < MAX_EPOCH; epoch++)
	{
		err = neural_learning(x,w,n_of_set,desired);
		printf("epoch= %d  avg error= %lf ", epoch, err);
		printf("bias_weight= %lf", w[0]);
		for (int i = 1; i <= NUM_INPUT_NODE; i++)
		{
			printf("weight[%d]=%lf", i, w[i]);
		}
		printf("\n");
		if (err == 0)
		{
			break;
		}
	}

	printf("\n------------------------학습 완료-------------------------------\n\n");

	neural_forward(x, w, n_of_set, output);
	for (int set = 0; set < n_of_set; set++)
	{
		printf("set: %d ", set);
		for (int i = 1; i <= NUM_INPUT_NODE; i++)
		{
			printf(" %lf ", x[set][i]);
		}
		printf("= %lf\n", output[set]);
	}

	/*계산
	for (int set = 0; set < NUM_DATA_SET; set++)
	{
		output = forward(x[set], w);

		printf("set %d %lf %lf = %lf\n", set, x[set][1], x[set][2], o);
	}
	*/

	//학습 후 가중치 값 출력
	printf("\nbias_weight= %lf\n", w[0]);
	for (int i = 1; i <= NUM_INPUT_NODE; i++)
	{
		printf("weight[%d]=%lf\n", i, w[i]);
	}

	return 0;
}

void initw(double w[NUM_INPUT_NODE + 1])
{
	//상수 가중치 할당
/*	w[0] = -0.5;//바이어스
	w[1] = 1.0;
	w[2] = 1.0;
*/

	srand(time(NULL));

	for (int i = 0; i <= NUM_INPUT_NODE; i++)
	{
		w[i] = (double)rand() / RAND_MAX - 0.5; //-0.5 ~ +0.5
	}

}

int getdata(double e[][NUM_INPUT_NODE + 1], double desired[NUM_DATA_SET])
{
	int nset_of_x = 0;
	int j = 1;//데이터의 개수
	
/*	while (scanf("%lf", &e[nset_of_x][j]) != EOF)
	{
		j++;
		if (j > NUM_INPUT_NODE)
		{
			j = 1;
			nset_of_x++;
		}
		if (nset_of_x == NUM_DATA_SET)
		{
			break;
		}
	}
*/

	e[0][0] = 1; //bias값
	e[0][1] = 0;
	e[0][2] = 0;
	desired[0] = 0;

	e[1][0] = 1; //bias값
	e[1][1] = 0;
	e[1][2] = 1;
	desired[1] = 1;

	e[2][0] = 1; //bias값
	e[2][1] = 1;
	e[2][2] = 0;
	desired[2] = 1;

	e[3][0] = 1; //bias값
	e[3][1] = 1;
	e[3][2] = 1;
	desired[3] = 0;

	nset_of_x = NUM_DATA_SET;

	return nset_of_x;
}

double forward(double input[NUM_INPUT_NODE+1],double weight[NUM_INPUT_NODE])
{
	double weight_sum,output;

	weight_sum = 0.0;
	weight_sum = weight[0] * 1;
	
	for (int i = 1; i <= NUM_INPUT_NODE; i++)
	{
		weight_sum += input[i] * weight[i];
	}
	
	output = ActivationFunction(weight_sum);

	return output;
}

double ActivationFunction(double sum)
{
	//계단함수 형태
	if (sum >= 0.0)
	{
		return 1.0;//활성
	}
	else
	{
		return 0.0;//비활성
	}
}

void neural_forward(double input[][NUM_INPUT_NODE + 1], double weight[NUM_INPUT_NODE], int n_of_set, double output[NUM_DATA_SET])
{
	for (int i = 0; i < n_of_set; i++)
	{
		output[i] = forward(input[i], weight);
	}
}

double neural_learning(double input[][NUM_INPUT_NODE + 1], double weight[NUM_INPUT_NODE], int n_of_set, double dout[NUM_DATA_SET])
{
	double out;
	double err;
	double error_sum;

	for (int set = 0; set < NUM_DATA_SET; set++)
	{
		out = forward(input[set], weight);
		err = dout[set] - out;
		weight[0] = weight[0] + LEARNING_RATE * input[set][0] * err; //bias 갱신
		for (int i = 1; i <= NUM_INPUT_NODE; i++)
		{
			weight[i] = weight[i] + LEARNING_RATE * input[set][i] * err; //가중치 변화
		}
	}

	error_sum = 0.0;

	for (int set = 0; set < NUM_DATA_SET; set++)
	{
		out = forward(input[set], weight);
		error_sum += (dout[set] - out) * (dout[set] - out);
	}

	return error_sum / NUM_DATA_SET;
}