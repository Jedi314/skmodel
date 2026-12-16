#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <mpi.h>
#include <cuda_runtime.h>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;

const double A1 = -0.1, B1 = 1.1;
const double A2 = -1.1, B2 = 1.1;
int M, N;
double h1, h2;

int nx, ny, gi0, gj0, ldy;
int left, right, down, up;
int coords[2], dims[2];
MPI_Comm cart;
MPI_Datatype coltype;

int idx(int i, int j) {return i*ldy + j;}
double x(int i) {return A1 + i*h1;}
double y(int j) {return A2 + j*h2;}
double v0(double x, double y) {return sin(x+y);}

double strip_mes(double c, double d, double t) {
    if (t <= 0) return 0;
    double high = min(d, sqrt(t));
    double low = max(c, -sqrt(t));
    if (high <= low) return 0;
    return t*(high-low) - (high*high*high-low*low*low)/3;
}

double mes(int i, int j) {
    double a = min(x(i) - 0.5*h1, 1.0);
    double b = min(x(i) + 0.5*h1, 1.0);
    double c = y(j) - 0.5*h2;
    double d = y(j) + 0.5*h2;
    return strip_mes(c,d,b) - strip_mes(c,d,a);
}

void split(int n, int P, int k, int& cnt, int& start) {
    int b = n/P;
    int r = n%P;
    cnt = b + (k < r ? 1 : 0);
    start = 1 + k*b + min(k,r);
}

void choose_dims(int p, int nxn, int nyn, int dims[2]) {
    double best = 1e300;
    for (int px=1; px<=p; px++) {
        if (p % px) continue;
        int py = p / px;
        if (px > nxn || py > nyn) continue;
        int xmin = nxn / px, xmax = (nxn + px - 1) / px;
        int ymin = nyn / py, ymax = (nyn + py - 1) / py;
        double slim = (double)xmin / ymax;
        double wide = (double)xmax / ymin;
        double pen = max(0.0, max(0.5 - slim, wide - 2.0));
        double comm = (double)nyn*(px-1) + (double)nxn*(py-1);
        double cost = pen*1e9 + comm;
        if (cost < best) {
            best = cost;
            dims[0] = px;
            dims[1] = py;
        }
    }
}

void exchange(vector<double>& f) {
    MPI_Sendrecv(&f[idx(nx,1)], ny, MPI_DOUBLE, right, 0,
                &f[idx(0,1)], ny, MPI_DOUBLE, left, 0, cart, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&f[idx(1,1)], ny, MPI_DOUBLE, left, 1,
                &f[idx(nx+1,1)], ny, MPI_DOUBLE, right, 1, cart, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&f[idx(1,ny)], 1, coltype, up, 2,
                &f[idx(1,0)], 1, coltype, down, 2, cart, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&f[idx(1,1)], 1, coltype, down, 3,
                &f[idx(1,ny+1)], 1, coltype, up, 3, cart, MPI_STATUS_IGNORE);
}

void set_border(vector<double>& a) {
    if (coords[1]==0)
        for (int i=0; i<=nx+1; i++) {
            int gi = gi0+i-1;
            a[idx(i,0)] = v0(x(gi), y(0));
        }
    if (coords[1]==dims[1]-1)
        for (int i=0; i<=nx+1; i++) {
            int gi = gi0+i-1;
            a[idx(i,ny+1)] = v0(x(gi), y(N));
        }
    if (coords[0]==0)
        for (int j=0; j<=ny+1; j++) {
            int gj = gj0+j-1;
            a[idx(0,j)] = v0(x(0), y(gj));
        }
    if (coords[0]==dims[0]-1)
        for (int j=0; j<=ny+1; j++) {
            int gj = gj0+j-1;
            a[idx(nx+1,j)] = v0(x(M), y(gj));
        }
}

double dot(const vector<double>& u, const vector<double>& v) {
    double s = 0;
    #pragma omp parallel for reduction(+:s) collapse(2)
    for (int i=1; i<=nx; i++)
        for (int j=1; j<=ny; j++)
            s += u[idx(i,j)] * v[idx(i,j)];
    double S;
    MPI_Allreduce(&s, &S, 1, MPI_DOUBLE, MPI_SUM, cart);
    return h1*h2*S;
}

__global__ void Aoperator(const double* w, double* Aw, const double* Q,
    int nx, int ny, int ldy, double h1_h1, double h2_h2) {
    
    const int i = 1 + blockIdx.y * blockDim.y + threadIdx.y;
    const int j = 1 + blockIdx.x * blockDim.x + threadIdx.x;

    if (i > nx || j > ny) {
        return;
    }

    const size_t ij = static_cast<size_t>(i) * ldy + j;
    const double center = w[ij];

    Aw[ij] = - (w[ij+ldy] - 2.0*center + w[ij-ldy]) / (h1_h1)
    - (w[ij+1] - 2.0*center + w[ij-1]) / (h2_h2) + Q[ij]*center;
}

struct GpuFields {
    double* storage;
    double* w;
    double* r;
    double* z;
    double* p;
    double* Ap;
    double* B;
    double* Q;
    double* G;
};

GpuFields gpu = {};
vector<double> halo_send;
vector<double> halo_recv;
const int dot_threads = 256;
int dot_blocks = 0;
double* dot_buffer_gpu = nullptr;

void prepare_gpu(const vector<double>& w, const vector<double>& G, const vector<double>& Q, int rank) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        fprintf(stderr, "Rank %d: no CUDA devices available\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    const int device = device_count == 1 ? 0 : rank;
    if (cudaSetDevice(device) != cudaSuccess) {
        fprintf(stderr, "Rank %d: cannot select GPU %d\n", rank, device);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    const size_t count = w.size();
    const size_t bytes = count * sizeof(double);
    if (cudaMalloc(&gpu.storage, 8*bytes) != cudaSuccess) {
        fprintf(stderr, "Rank %d: cannot allocate GPU arrays\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    gpu.w = gpu.storage;
    gpu.r = gpu.storage + count;
    gpu.z = gpu.storage + 2*count;
    gpu.p = gpu.storage + 3*count;
    gpu.Ap = gpu.storage + 4*count;
    gpu.B = gpu.storage + 5*count;
    gpu.G = gpu.storage + 6*count;
    gpu.Q = gpu.storage + 7*count;

    if ((cudaMemcpy(gpu.w, w.data(), bytes, cudaMemcpyHostToDevice)) != cudaSuccess ||
    (cudaMemcpy(gpu.G, G.data(), bytes, cudaMemcpyHostToDevice)) != cudaSuccess ||
    (cudaMemcpy(gpu.Q, Q.data(), bytes, cudaMemcpyHostToDevice)) != cudaSuccess ||
    (cudaMemset(gpu.p, 0, bytes)) != cudaSuccess) {
        fprintf(stderr, "Rank %d: cannot initialize GPU arrays\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    halo_send.resize(max(nx, ny));
    halo_recv.resize(max(nx, ny));
    dot_blocks = min(1024, (nx*ny + dot_threads - 1) / dot_threads);
    const int part_count = dot_blocks * (dot_threads / 32);
    const size_t dot_bytes = (part_count + 1) * sizeof(double);
    if (cudaMalloc(&dot_buffer_gpu, dot_bytes) != cudaSuccess) {
        fprintf(stderr, "Rank %d: can't allocate dot buffer\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
}

void A_gpu(const double* w_gpu, double* Aw_gpu) {
    const dim3 block(32, 8);
    const dim3 grid((ny + block.x - 1) / block.x, (nx + block.y - 1) / block.y);
    Aoperator<<<grid, block>>>(w_gpu, Aw_gpu, gpu.Q, nx, ny, ldy, h1*h1, h2*h2);
}

void exchange_gpu_edge(double* field_gpu, int send_start, int recv_start, int rows, int cols, int dest, int source, int tag) {
    const size_t width = static_cast<size_t>(cols) * sizeof(double);
    const size_t gpu_pitch = static_cast<size_t>(ldy) * sizeof(double);
    const int count = rows * cols;

    if (dest != MPI_PROC_NULL) {
        cudaMemcpy2D(halo_send.data(), width, field_gpu + send_start, gpu_pitch, width, rows, cudaMemcpyDeviceToHost);
    }
    MPI_Sendrecv(halo_send.data(), count, MPI_DOUBLE, dest, tag, halo_recv.data(), count, MPI_DOUBLE, source, tag, cart, MPI_STATUS_IGNORE);
    if (source != MPI_PROC_NULL) {
        cudaMemcpy2D(field_gpu + recv_start, gpu_pitch, halo_recv.data(), width, width, rows, cudaMemcpyHostToDevice);
    }
}

void exchange_gpu(double* field_gpu) {
    if (dims[0] > 1) {
        exchange_gpu_edge(field_gpu, idx(nx, 1), idx(0, 1), 1, ny, right, left, 0);
        exchange_gpu_edge(field_gpu, idx(1, 1), idx(nx + 1, 1), 1, ny, left, right, 1);
    }
    if (dims[1] > 1) {
        exchange_gpu_edge(field_gpu, idx(1, ny), idx(1, 0), nx, 1, up, down, 2);
        exchange_gpu_edge(field_gpu, idx(1, 1), idx(1, nx + 1), nx, 1, down, up, 3);
    }
}

__global__ void residual_gpu(double* r, const double* G, int nx, int ny, int ldy) {
    const int i = 1 + blockIdx.y * blockDim.y + threadIdx.y;
    const int j = 1 + blockIdx.x * blockDim.x + threadIdx.x;
    if (i > nx || j > ny) {
        return;
    }
    const size_t ij = static_cast<size_t>(i) * ldy + j;
    r[ij] = G[ij] - r[ij];
}

__global__ void precondition_gpu(const double* r, double* z, double* Q, int nx, int ny, int ldy, double diag) {
    const int i = 1 + blockIdx.y * blockDim.y + threadIdx.y;
    const int j = 1 + blockIdx.x * blockDim.x + threadIdx.x;
    if (i > nx || j > ny) {
        return;
    }
    const size_t ij = static_cast<size_t>(i) * ldy + j;
    z[ij] = r[ij] / (diag + Q[ij]);
}

__global__ void update_solution_gpu(double* w, double* r, const double* p, const double* Ap, int nx, int ny, int ldy, double alpha, bool update_residual) {
    const int i = 1 + blockIdx.y * blockDim.y + threadIdx.y;
    const int j = 1 + blockIdx.x * blockDim.x + threadIdx.x;
    if (i > nx || j > ny) {
        return;
    }
    const size_t ij = static_cast<size_t>(i) * ldy + j;
    w[ij] += alpha * p[ij];
    if (update_residual) {
        r[ij] -= alpha * Ap[ij];
    }
}

__global__ void update_direction_gpu(double* p, const double* z, int nx, int ny, int ldy, double beta) {
    const int i = 1 + blockIdx.y * blockDim.y + threadIdx.y;
    const int j = 1 + blockIdx.x * blockDim.x + threadIdx.x;
    if (i > nx || j > ny) {
        return;
    }
    const size_t ij = static_cast<size_t>(i) * ldy + j;
    p[ij] = (beta == 0.0) ? z[ij] : z[ij] + beta * p[ij];
}

__device__ double warp_sum(double sum) {
    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    return sum;
}

__global__ void dot_parts(const double* u, const double* v, double* parts, int points, int ny, int ldy) {
    const int first = blockIdx.x * blockDim.x + threadIdx.x;
    const int step = gridDim.x * blockDim.x;
    double sum = 0.0;
    for (int k = first; k < points; k += step) {
        const int i = 1 + k / ny;
        const int j = 1 + k % ny;
        const size_t ij = static_cast<size_t>(i) * ldy + j;
        sum += u[ij] * v[ij];
    }
    sum = warp_sum(sum);
    if (threadIdx.x % 32 == 0) {
        const int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        parts[warp] = sum;
    }
}

__global__ void dot_final(const double* parts, int count, double* result) {
    double sum = 0.0;
    for (int k = threadIdx.x; k < count; k += blockDim.x) {
        sum += parts[k];
    }
    sum = warp_sum(sum);
    if (threadIdx.x == 0) {
        *result = sum;
    }
}

double dot_gpu(const double* u, const double* v) {
    const int part_count = dot_blocks * (dot_threads / 32);
    double* result_gpu = dot_buffer_gpu + part_count;

    dot_parts<<<dot_blocks, dot_threads>>>(u, v, dot_buffer_gpu, nx*ny, ny, ldy);
    dot_final<<<1, 32>>>(dot_buffer_gpu, part_count, result_gpu);

    double local_sum = 0.0;
    if (cudaMemcpy(&local_sum, result_gpu, sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
        fprintf(stderr, "Can't read GPU dot product\n");
        MPI_Abort(cart, EXIT_FAILURE);
    }
    double global_sum;
    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, cart);
    return h1*h2*global_sum;
}

void A(const vector<double>& w, vector<double>& Aw, const vector<double>& Q) {
    #pragma omp parallel for collapse(2)
    for (int i=1; i<=nx; i++)
        for (int j=1; j<=ny; j++) {
            int ij = idx(i,j);
            Aw[ij] = - (w[idx(i+1,j)] - 2*w[ij] + w[idx(i-1,j)]) / (h1*h1)
                     - (w[idx(i,j+1)] - 2*w[ij] + w[idx(i,j-1)]) / (h2*h2) + Q[ij]*w[ij];
        }
}

void preconditioner(const vector<double>& r, vector<double>& z, const vector<double>& Q) {
    #pragma omp parallel for collapse(2)
    for (int i=1; i<=nx; i++)
        for (int j=1; j<=ny; j++) {
            int ij = idx(i,j);
            z[ij] = r[ij] / (2/(h1*h1) + 2/(h2*h2) + Q[ij]);
        }
}

void residual(vector<double>& w, vector<double>& r, vector<double>& G, const vector<double>& Q) {
    exchange(w);
    A(w,r,Q);
    #pragma omp parallel for collapse(2)
    for (int i=1; i<=nx; i++)
        for (int j=1; j<=ny; j++) {
            int ij = idx(i,j);
            r[ij] = G[ij]-r[ij];
        }
}

void gather_solution(const vector<double>& w, vector<double>& full, int rank, int size) {
    if (rank == 0) {
        full.assign((size_t)(M+1)*(N+1), 0.0);
        for (int i=0; i<=M; i++) {
            full[(size_t)i*(N+1)+0] = v0(x(i), y(0));
            full[(size_t)i*(N+1)+N] = v0(x(i), y(N));
        }
        for (int j=0; j<=N; j++) {
            full[(size_t)0*(N+1)+j] = v0(x(0), y(j));
            full[(size_t)M*(N+1)+j] = v0(x(M), y(j));
        }
    }
    if (rank != 0)
        for (int i=1; i<=nx; i++)
            MPI_Send(&w[idx(i,1)], ny, MPI_DOUBLE, 0, 100, cart);
    if (rank == 0) {
        int c[2], s_nx, s_gi0, s_ny, s_gj0;
        for (int src=1; src<size; src++) {
            MPI_Cart_coords(cart, src, 2, c);
            split(M-1, dims[0], c[0], s_nx, s_gi0);
            split(N-1, dims[1], c[1], s_ny, s_gj0);
            for (int i=1; i<=s_nx; i++)
                MPI_Recv(&full[(size_t)(s_gi0+i-1)*(N+1) + s_gj0],
                    s_ny, MPI_DOUBLE, src, 100, cart, MPI_STATUS_IGNORE);
        }
        for (int i=1; i<=nx; i++)
            for (int j=1; j<=ny; j++)
                full[(size_t)(gi0+i-1)*(N+1) + (gj0+j-1)] = w[idx(i,j)];
    }
}

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int size, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    M = atoi(argv[1]);
    N = atoi(argv[2]);
    double delta = atof(argv[3]);
    h1 = (B1-A1) / M;
    h2 = (B2-A2) / N;
    double h = max(h1,h2);
    double eps = h*h;

    int periods[2] = {0,0};
    choose_dims(size, M-1, N-1, dims);
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    MPI_Comm_rank(cart, &rank);
    MPI_Cart_coords(cart, rank, 2, coords);
    MPI_Cart_shift(cart, 0, 1, &left, &right);
    MPI_Cart_shift(cart, 1, 1, &down, &up);

    split(M-1, dims[0], coords[0], nx, gi0);
    split(N-1, dims[1], coords[1], ny, gj0);
    ldy = ny+2;
    
    MPI_Type_vector(nx, 1, ldy, MPI_DOUBLE, &coltype);
    MPI_Type_commit(&coltype);

    size_t sz = (size_t)(nx+2) * (ny+2);
    vector<double> G(sz, 0.0), Q(sz, 0.0);

    for (int i=1; i<=nx; i++)
        for (int j=1; j<=ny; j++) {
            int ij = idx(i,j);
            int gi = gi0+i-1;
            int gj = gj0+j-1;
            double S_ij = mes(gi,gj);
            Q[ij] = (h1*h2 - S_ij) / (h1*h2*eps*eps);
            G[ij] = S_ij/(h1*h2) + Q[ij]*v0(x(gi),y(gj));
        }

    vector<double> w(sz, 0.0);
    set_border(w);

    prepare_gpu(w, G, Q, rank);
    const dim3 block(32, 8);
    const dim3 grid((ny + block.x - 1) / block.x, (nx + block.y - 1) / block.y);
    const double diag = 2.0 / (h1*h1) + 2.0 / (h2*h2);

    MPI_Barrier(cart);
    double t0 = MPI_Wtime();

    exchange_gpu(gpu.w);
    A_gpu(gpu.w, gpu.r);
    residual_gpu<<<grid, block>>>(gpu.r, gpu.G, nx, ny, ldy);
    const size_t row_bytes = static_cast<size_t>(ldy) * sizeof(double);
    const size_t inner_bytes = static_cast<size_t>(ny) * sizeof(double);
    const size_t first_inner = idx(1,1);
    if (cudaMemcpy2D(gpu.B + first_inner, row_bytes, gpu.r + first_inner, row_bytes, 
        inner_bytes, nx, cudaMemcpyDeviceToDevice) != cudaSuccess) {
        fprintf(stderr, "Rank %d: can't copy initial residual\n", rank);
        MPI_Abort(cart, EXIT_FAILURE);
    }
    precondition_gpu<<<grid, block>>>(gpu.r, gpu.z, gpu.Q, nx, ny, ldy, diag);
    update_direction_gpu<<<grid, block>>>(gpu.p, gpu.z, nx, ny, ldy, 0.0);
    double zr = dot_gpu(gpu.z, gpu.r);
    int k = 0, restart_counter = 0, max_k = (M-1)*(N-1);
    double J_prev = 0;
    bool restart_flg = false;
    const char* stop = "max_k";
    while (k < max_k) {
        k++;
        exchange_gpu(gpu.p);
        A_gpu(gpu.p, gpu.Ap);
        const double alpha = zr / dot_gpu(gpu.Ap, gpu.p);
        update_solution_gpu<<<grid, block>>>(gpu.w, gpu.r, gpu.p, gpu.Ap, nx, ny, ldy, alpha, true);
        const double Bw = dot_gpu(gpu.B, gpu.w);
        const double rw = dot_gpu(gpu.r, gpu.w);
        const double J = -0.5 * (Bw + rw);
        if (J > J_prev + 1e-10 * fabs(J_prev)) {
            update_solution_gpu<<<grid, block>>>(gpu.w, gpu.r, gpu.p, gpu.Ap, nx, ny, ldy, -alpha, false);
            if (restart_flg) {
                stop = "J";
                break;
            }
            exchange_gpu(gpu.w);
            A_gpu(gpu.w, gpu.r);
            residual_gpu<<<grid, block>>>(gpu.r, gpu.G, nx, ny, ldy);
            precondition_gpu<<<grid, block>>>(gpu.r, gpu.z, gpu.Q, nx, ny, ldy, diag);
            update_direction_gpu<<<grid, block>>>(gpu.p, gpu.z, nx, ny, ldy, 0.0);
            zr = dot_gpu(gpu.z, gpu.r);
            restart_flg = true;
            restart_counter++;
            continue;
        }
        J_prev = J;
        restart_flg = false;
        const double diff = fabs(alpha) * sqrt(dot_gpu(gpu.p, gpu.p));
        if (diff < delta) {
            stop = "delta";
            break;
        }
        precondition_gpu<<<grid, block>>>(gpu.r, gpu.z, gpu.Q, nx, ny, ldy, diag);
        const double new_zr = dot_gpu(gpu.z, gpu.r);
        const double beta = new_zr / zr;
        zr = new_zr;
        update_direction_gpu<<<grid, block>>>(gpu.p, gpu.z, nx, ny, ldy, beta);
    }

    if (cudaDeviceSynchronize() != cudaSuccess) {
        fprintf(stderr, "Rank %d: GPU solver failed\n", rank);
        MPI_Abort(cart, EXIT_FAILURE);
    }
    double t = MPI_Wtime() - t0, tmax;
    int threads = 1;
    #ifdef _OPENMP
        #pragma omp parallel
        {
            #pragma omp single
            threads = omp_get_num_threads();
        }
    #endif
    MPI_Reduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, cart);
    if (cudaMemcpy(w.data(), gpu.w, w.size() * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
        fprintf(stderr, "Rank %d: can't copy solution from GPU\n", rank);
        MPI_Abort(cart, EXIT_FAILURE);
    }
    cudaFree(dot_buffer_gpu);
    cudaFree(gpu.storage);
    vector<double> full;
    gather_solution(w, full, rank, size);
    if (rank == 0) {
        printf("M=%d N=%d threads=%d procs=%d (%dx%d) iterations=%d time=%.6f stop=%s restart_counter=%d\n",
               M, N, threads, size, dims[0], dims[1], k, tmax, stop, restart_counter);
        FILE* f = fopen(argv[4], "wb");
        if (!f) fprintf(stderr, "can't open %s\n", argv[4]);
        else {
            fwrite(full.data(), sizeof(double), full.size(), f);
            fclose(f);
        }
    }
    MPI_Type_free(&coltype);
    MPI_Finalize();
    return 0;
}
