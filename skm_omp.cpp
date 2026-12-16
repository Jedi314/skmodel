#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <omp.h>

using namespace std;

const double A1 = -0.1, B1 = 1.1;
const double A2 = -1.1, B2 = 1.1;
int M, N;
double h1, h2;

int idx(int i, int j) {return i*(N+1) + j;}
double x(int i) {return A1 + i*h1;}
double y(int j) {return A2 + j*h2;}
double v0(double x, double y) {return sin(x+y);}

double time_right_now() {
    return omp_get_wtime();
}

double time_A = 0.0;
double time_dot = 0.0;
double time_precond = 0.0;
double time_residual = 0.0;
double time_update = 0.0;
double time_rollback = 0.0;
double time_direction = 0.0;

double dot(const vector<double>& u, const vector<double>& v) {
    double s = 0;
    const double loop_start = time_right_now();
    #pragma omp parallel for reduction(+:s) collapse(2)
    for (int i=1; i<M; i++)
        for (int j=1; j<N; j++)
            s += u[idx(i,j)] * v[idx(i,j)];
    time_dot += time_right_now() - loop_start;
    return h1*h2*s;
}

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

void A(const vector<double>& w, vector<double>& Aw, const vector<double>& Q) {
    const double loop_start = time_right_now();
    #pragma omp parallel for collapse(2)
    for (int i=1; i<M; i++)
        for (int j=1; j<N; j++) {
            int ij = idx(i,j);
            Aw[ij] = - (w[idx(i+1,j)] - 2*w[ij] + w[idx(i-1,j)]) / (h1*h1)
                     - (w[idx(i,j+1)] - 2*w[ij] + w[idx(i,j-1)]) / (h2*h2) + Q[ij]*w[ij];
        }
    time_A += time_right_now() - loop_start;
}

void preconditioner(const vector<double>& r, vector<double>& z, const vector<double>& Q) {
    const double loop_start = time_right_now();
    #pragma omp parallel for collapse(2)
    for (int i=1; i<M; i++)
        for (int j=1; j<N; j++) {
            int ij = idx(i,j);
            z[ij] = r[ij] / (2/(h1*h1) + 2/(h2*h2) + Q[ij]);
        }
    time_precond += time_right_now() - loop_start;
}

void residual(const vector<double>& w, vector<double>& r, const vector<double>& G, const vector<double>& Q) {
    A(w,r,Q);
    const double loop_start = time_right_now();
    #pragma omp parallel for collapse(2)
    for (int i=1; i<M; i++)
        for (int j=1; j<N; j++) {
            int ij = idx(i,j);
            r[ij] = G[ij]-r[ij];
        }
    time_residual += time_right_now() - loop_start;
}
 
int main(int argc, char** argv) {
    const double program_start = time_right_now();
    M = atoi(argv[1]);
    N = atoi(argv[2]);
    double delta = atof(argv[3]);
    h1 = (B1-A1) / M;
    h2 = (B2-A2) / N;
    double h = max(h1,h2);
    double eps = h*h;
    vector<double> G((M+1)*(N+1), 0.0), Q((M+1)*(N+1), 0.0);
    #pragma omp parallel for collapse(2)
    for (int i=1; i<M; i++)
        for (int j=1; j<N; j++) {
            int ij = idx(i,j);
            double S_ij = mes(i,j);
            Q[ij] = (h1*h2 - S_ij) / (h1*h2*eps*eps);
            G[ij] = S_ij/(h1*h2) + Q[ij]*v0(x(i),y(j));
        }
    vector<double> w((M+1)*(N+1), 0.0);
    for (int i=0; i<=M; i++) {
        w[idx(i,0)] = v0(x(i),y(0));
        w[idx(i,N)] = v0(x(i),y(N));
    }
    for (int j=0; j<=N; j++) {
        w[idx(0,j)] = v0(x(0),y(j));
        w[idx(M,j)] = v0(x(M),y(j));
    }
    vector<double> r((M+1)*(N+1), 0.0), z((M+1)*(N+1), 0.0), p((M+1)*(N+1), 0.0), Ap((M+1)*(N+1), 0.0);
    
    double t0 = time_right_now();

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
        A(p,Ap,Q);
        double alpha = zr / dot(Ap,p);
        const double update_start = time_right_now();
        #pragma omp parallel for collapse(2)
        for (int i=1; i<M; i++)
            for (int j=1; j<N; j++) {
                int ij = idx(i,j);
                w[ij] += alpha * p[ij];
                r[ij] -= alpha * Ap[ij];
            }
        time_update += time_right_now() - update_start;
        double J = -0.5 * (dot(B,w)+dot(r,w));
        if (J > J_prev + 1e-10*fabs(J_prev)) {
            const double rollback_start = time_right_now();
            #pragma omp parallel for collapse(2)
            for (int i=1; i<M; i++)
                for (int j=1; j<N; j++) {
                    int ij = idx(i,j);
                    w[ij] -= alpha * p[ij];
                }
            time_rollback += time_right_now() - rollback_start;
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
        const double direction_start = time_right_now();
        #pragma omp parallel for collapse(2)
        for (int i=1; i<M; i++)
            for (int j=1; j<N; j++) {
                int ij = idx(i,j);
                p[ij] = z[ij] + beta*p[ij];
            }
        time_direction += time_right_now() - direction_start;
    }
    
    double t = time_right_now() - t0;
    const double finish_start = time_right_now();
    int threads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }
    printf("M=%d N=%d threads=%d iterations=%d time=%.6f stop=%s restart_counter=%d\n",
       M, N, threads, k, t, stop, restart_counter);
    
       FILE* f = fopen(argv[4], "wb");
    if (!f) {
        fprintf(stderr, "can't open %s\n", argv[4]);
        return 1;
    }
    fwrite(w.data(), sizeof(double), w.size(), f);
    fclose(f);
    const double finish_end = time_right_now();
    printf("init=%.6f finish=%.6f total=%.6f\n",
        t0 - program_start,
        finish_end - finish_start,
        finish_end - program_start);
    printf("A=%.6f dot=%.6f precondition=%.6f residual=%.6f "
       "update=%.6f rollback=%.6f direction=%.6f\n",
       time_A, time_dot, time_precond, time_residual,
       time_update, time_rollback, time_direction);
    return 0;
}

