#include "utils_1d.h"
#include <limits.h>

#ifndef HEAT_TIME_BLOCK
#define HEAT_TIME_BLOCK 64
#endif

int heat_eqn_solver_1d(double *heat_array, double *err, size_t num_pts)
{
    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    if (num_pts == 0 || num_pts >= (size_t)INT_MAX || world_size < 1)
        return -1;

    const double dx = 1.0 / (num_pts + 1);
    const double dt = 0.5 * dx * dx;
    const double alpha = dt / (dx * dx);

    const size_t q = num_pts / (size_t)world_size;
    const size_t rem = num_pts % (size_t)world_size;
    const size_t wr = (size_t)world_rank;
    const size_t local_n = q + (wr < rem);
    const size_t begin = 1 + wr * q + (wr < rem ? wr : rem);

    MPI_Comm comm = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, local_n ? 1 : MPI_UNDEFINED,
                   world_rank, &comm);
    if (comm == MPI_COMM_NULL)
        return 0;

    int rank, active;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &active);

    size_t depth_max = HEAT_TIME_BLOCK > 0 ? (size_t)HEAT_TIME_BLOCK : 1;
    size_t smallest = num_pts / (size_t)active;
    if (depth_max > smallest)
        depth_max = smallest;
    if (depth_max > ITER)
        depth_max = ITER;
    if (depth_max == 0)
        depth_max = 1;

    const size_t base = depth_max;
    const size_t len = local_n + 2 * base;
    double *buf0 = malloc(len * sizeof(double));
    double *buf1 = malloc(len * sizeof(double));
    int *counts = NULL, *displs = NULL;
    if (rank == 0) {
        counts = malloc((size_t)active * sizeof(*counts));
        displs = malloc((size_t)active * sizeof(*displs));
    }

    int ok = buf0 != NULL && buf1 != NULL &&
             (rank != 0 || (counts != NULL && displs != NULL));
    int all_ok = 0;
    MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
    if (!all_ok) {
        free(buf0);
        free(buf1);
        free(counts);
        free(displs);
        MPI_Comm_free(&comm);
        return -1;
    }

    memcpy(buf0 + base, heat_array + begin, local_n * sizeof(double));
    double *curr = buf0;
    double *next = buf1;
    double e0 = 0.0, e1 = 0.0, e2 = 0.0, e3 = 0.0;

    enum { TAG_TO_LEFT = 10, TAG_TO_RIGHT = 11 };

    for (size_t done = 0; done < ITER; ) {
        size_t h = depth_max;
        if (h > ITER - done)
            h = ITER - done;


        MPI_Request requests[4];
        int nr = 0;
        if (rank > 0) {
            MPI_Irecv(curr + base - h, (int)h, MPI_DOUBLE,
                      rank - 1, TAG_TO_RIGHT, comm, &requests[nr++]);
            MPI_Isend(curr + base, (int)h, MPI_DOUBLE,
                      rank - 1, TAG_TO_LEFT, comm, &requests[nr++]);
        }
        if (rank + 1 < active) {
            MPI_Irecv(curr + base + local_n, (int)h, MPI_DOUBLE,
                      rank + 1, TAG_TO_LEFT, comm, &requests[nr++]);
            MPI_Isend(curr + base + local_n - h, (int)h, MPI_DOUBLE,
                      rank + 1, TAG_TO_RIGHT, comm, &requests[nr++]);
        }
        if (nr)
            MPI_Waitall(nr, requests, MPI_STATUSES_IGNORE);

        if (rank == 0)
            curr[base - 1] = 0.0;
        if (rank == active - 1)
            curr[base + local_n] = 0.0;

        for (size_t s = 0; s < h; ++s) {
            const size_t extra = h - s - 1;
            const double *restrict src = curr;
            double *restrict dst = next;

            if (rank > 0) {
                for (size_t j = base - extra; j < base; ++j) {
                    dst[j] = src[j] + alpha *
                            (src[j - 1] - 2.0 * src[j] + src[j + 1]);
                }
            }

            const size_t stop = base + local_n;
            size_t j = base;
            for (; stop - j >= 4; j += 4) {
                const double a0 = src[j];
                const double a1 = src[j + 1];
                const double a2 = src[j + 2];
                const double a3 = src[j + 3];
                const double n0 = a0 + alpha * (src[j - 1] - 2.0 * a0 + a1);
                const double n1 = a1 + alpha * (a0 - 2.0 * a1 + a2);
                const double n2 = a2 + alpha * (a1 - 2.0 * a2 + a3);
                const double n3 = a3 + alpha * (a2 - 2.0 * a3 + src[j + 4]);
                dst[j]     = n0;
                dst[j + 1] = n1;
                dst[j + 2] = n2;
                dst[j + 3] = n3;
                e0 += dx * fabs(n0 - a0);
                e1 += dx * fabs(n1 - a1);
                e2 += dx * fabs(n2 - a2);
                e3 += dx * fabs(n3 - a3);
            }
            for (; j < stop; ++j) {
                const double old = src[j];
                const double val = old + alpha *
                    (src[j - 1] - 2.0 * old + src[j + 1]);
                dst[j] = val;
                e0 += dx * fabs(val - old);
            }

            if (rank + 1 < active) {
                for (size_t j = stop; j < stop + extra; ++j) {
                    dst[j] = src[j] + alpha *
                            (src[j - 1] - 2.0 * src[j] + src[j + 1]);
                }
            }

            if (rank == 0)
                dst[base - 1] = 0.0;
            if (rank == active - 1)
                dst[stop] = 0.0;

            double *tmp = curr;
            curr = next;
            next = tmp;
        }
        done += h;
    }

    if (rank == 0) {
        for (int k = 0; k < active; ++k) {
            const size_t kr = (size_t)k;
            counts[k] = (int)(q + (kr < rem));
            displs[k] = (int)(1 + kr * q + (kr < rem ? kr : rem));
        }
        heat_array[0] = 0.0;
        heat_array[num_pts + 1] = 0.0;
    }
    MPI_Gatherv(curr + base, (int)local_n, MPI_DOUBLE,
                heat_array, counts, displs, MPI_DOUBLE, 0, comm);

    const double local_err = (e0 + e1) + (e2 + e3);
    MPI_Reduce(&local_err, rank == 0 ? err : NULL,
               1, MPI_DOUBLE, MPI_SUM, 0, comm);

    free(buf0);
    free(buf1);
    free(counts);
    free(displs);
    MPI_Comm_free(&comm);
    return 0;
}
