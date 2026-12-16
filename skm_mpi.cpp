#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <mpi.h>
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
double time_A = 0.0;
double time_dot = 0.0;
double time_precond = 0.0;
double time_residual = 0.0;
double time_update = 0.0;
double time_rollback = 0.0;
double time_direction = 0.0;
double halo_mpi_time = 0.0;
double dot_mpi_time = 0.0;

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
    const double mpi_start = MPI_Wtime();
    MPI_Sendrecv(&f[idx(nx,1)], ny, MPI_DOUBLE, right, 0,
                &f[idx(0,1)], ny, MPI_DOUBLE, left, 0, cart, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&f[idx(1,1)], ny, MPI_DOUBLE, left, 1,
                &f[idx(nx+1,1)], ny, MPI_DOUBLE, right, 1, cart, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&f[idx(1,ny)], 1, coltype, up, 2,
                &f[idx(1,0)], 1, coltype, down, 2, cart, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&f[idx(1,1)], 1, coltype, down, 3,
                &f[idx(1,ny+1)], 1, coltype, up, 3, cart, MPI_STATUS_IGNORE);
    halo_mpi_time += MPI_Wtime() - mpi_start;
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
    const double loop_start = MPI_Wtime();
    #pragma omp parallel for reduction(+:s) collapse(2)
    for (int i=1; i<=nx; i++)
        for (int j=1; j<=ny; j++)
            s += u[idx(i,j)] * v[idx(i,j)];
    time_dot += MPI_Wtime() - loop_start;
    double S;
    const double mpi_start = MPI_Wtime();
    MPI_Allreduce(&s, &S, 1, MPI_DOUBLE, MPI_SUM, cart);
    dot_mpi_time += MPI_Wtime() - mpi_start;
    return h1*h2*S;
}

void A(const vector<double>& w, vector<double>& Aw, const vector<double>& Q) {
    const double loop_start = MPI_Wtime();
    #pragma omp parallel for collapse(2)
    for (int i=1; i<=nx; i++)
        for (int j=1; j<=ny; j++) {
            int ij = idx(i,j);
            Aw[ij] = - (w[idx(i+1,j)] - 2*w[ij] + w[idx(i-1,j)]) / (h1*h1)
                     - (w[idx(i,j+1)] - 2*w[ij] + w[idx(i,j-1)]) / (h2*h2) + Q[ij]*w[ij];
        }
    time_A += MPI_Wtime() - loop_start;
}

void preconditioner(const vector<double>& r, vector<double>& z, const vector<double>& Q) {
    const double loop_start = MPI_Wtime();
    #pragma omp parallel for collapse(2)
    for (int i=1; i<=nx; i++)
        for (int j=1; j<=ny; j++) {
            int ij = idx(i,j);
            z[ij] = r[ij] / (2/(h1*h1) + 2/(h2*h2) + Q[ij]);
        }
    time_precond += MPI_Wtime() - loop_start;
}

void residual(vector<double>& w, vector<double>& r, vector<double>& G, const vector<double>& Q) {
    exchange(w);
    A(w,r,Q);
    const double loop_start = MPI_Wtime();
    #pragma omp parallel for collapse(2)
    for (int i=1; i<=nx; i++)
        for (int j=1; j<=ny; j++) {
            int ij = idx(i,j);
            r[ij] = G[ij]-r[ij];
        }
    time_residual += MPI_Wtime() - loop_start;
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
    const double program_start = MPI_Wtime();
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

    vector<double> r(sz, 0.0), z(sz, 0.0), p(sz, 0.0), Ap(sz, 0.0);
    MPI_Barrier(cart);
    double t0 = MPI_Wtime();
    const double init_time = t0 - program_start;

    residual(w,r,G,Q);
    vector<double> B = r;
    preconditioner(r,z,Q);
    p = z;
    double zr = dot(z,r);
    int k = 0, restart_counter = 0, max_k = (M-1)*(N-1);
    double J_prev = 0;
    bool restart_flg = false;
    const char* stop = "max_k";
    double diff = 0;
    while (k < max_k) {
        k++;
        exchange(p);
        A(p,Ap,Q);
        double alpha = zr / dot(Ap,p);
        const double update_start = MPI_Wtime();
        #pragma omp parallel for collapse(2)
        for (int i=1; i<=nx; i++)
            for (int j=1; j<=ny; j++) {
                int ij = idx(i,j);
                w[ij] += alpha * p[ij];
                r[ij] -= alpha * Ap[ij];
            }
        time_update += MPI_Wtime() - update_start;
        double J = -0.5 * (dot(B,w)+dot(r,w));
        if (J > J_prev + 1e-10*fabs(J_prev)) {
            const double rollback_start = MPI_Wtime();
            #pragma omp parallel for collapse(2)
            for (int i=1; i<=nx; i++)
                for (int j=1; j<=ny; j++) {
                    int ij = idx(i,j);
                    w[ij] -= alpha * p[ij];
                }
            time_rollback += MPI_Wtime() - rollback_start;
            if (restart_flg) {
                stop = "J";
                break;
            }
            residual(w,r,G,Q);
            preconditioner(r,z,Q);
            p = z;
            zr = dot(z,r);
            restart_flg = true;
            restart_counter++;
            continue;
        }
        J_prev = J;
        restart_flg = false;
        diff = fabs(alpha) * sqrt(dot(p,p));
        if (diff < delta) {
            stop = "delta";
            break;
        }
        preconditioner(r,z,Q);
        double new_zr = dot(z,r);
        double beta = new_zr / zr;
        zr = new_zr;
        const double direction_start = MPI_Wtime();
        #pragma omp parallel for collapse(2)
        for (int i=1; i<=nx; i++)
            for (int j=1; j<=ny; j++) {
                int ij = idx(i,j);
                p[ij] = z[ij] + beta*p[ij];
            }
        time_direction += MPI_Wtime() - direction_start;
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
    const double finish_start = MPI_Wtime();
    vector<double> full;
    const double gather_start = MPI_Wtime();
    gather_solution(w, full, rank, size);
    const double gather_time = MPI_Wtime() - gather_start;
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
    const double finish_end = MPI_Wtime();
    double local_times[] = { init_time, finish_end - finish_start, finish_end - program_start,
        time_A, time_dot, time_precond, time_residual, time_update, time_rollback, time_direction,
        halo_mpi_time, dot_mpi_time, gather_time};
    double max_times[13];
    MPI_Reduce(local_times, max_times, 13, MPI_DOUBLE, MPI_MAX, 0, cart);
    if (rank == 0) {
        printf("init=%.6f finish=%.6f total=%.6f\n",
            max_times[0], max_times[1], max_times[2]);
        printf("A=%.6f dot=%.6f precondition=%.6f residual=%.6f "
            "update=%.6f rollback=%.6f direction=%.6f\n",
            max_times[3], max_times[4], max_times[5], max_times[6],
            max_times[7], max_times[8], max_times[9]);
        printf("mpi_halo=%.6f mpi_dot=%.6f\n", max_times[10], max_times[11]);
        printf("mpi_gather=%.6f\n", max_times[12]);
    }
    MPI_Finalize();
    return 0;
}
