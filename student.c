#include "utils_1d.h"
#include <limits.h>

static inline void update_point(double *next, const double *current,
                                size_t j, double left, double right,
                                double alpha, double dx, double *local_err)
{
    next[j] = current[j] + alpha * (left - 2.0 * current[j] + right);
    *local_err += dx * fabs(next[j] - current[j]);
}

int heat_eqn_solver_1d(double *heat_array, double *err, size_t num_pts)
{
    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    if (num_pts == 0 || num_pts >= (size_t)INT_MAX)
        return -1;

    double dx = 1.0 / (num_pts + 1);
    double dt = 0.5 * dx * dx;
    double alpha = dt / (dx * dx);

    size_t q = num_pts / (size_t)world_size;
    size_t s = num_pts % (size_t)world_size;
    size_t r = (size_t)world_rank;
    size_t local_n = q + (r < s);
    size_t begin = 1 + r * q + (r < s ? r : s);
    size_t end = begin + local_n;

    MPI_Comm work_comm = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, local_n > 0 ? 1 : MPI_UNDEFINED,
                   world_rank, &work_comm);

    if (work_comm == MPI_COMM_NULL)
        return 0;

    int rank, active;
    MPI_Comm_rank(work_comm, &rank);
    MPI_Comm_size(work_comm, &active);

    double *aux = malloc((num_pts + 2) * sizeof(*aux));
    int *counts = NULL;
    int *displs = NULL;
    if (rank == 0) {
        counts = malloc((size_t)active * sizeof(*counts));
        displs = malloc((size_t)active * sizeof(*displs));
    }

    int local_ok = aux != NULL &&
                   (rank != 0 || (counts != NULL && displs != NULL));
    int all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, work_comm);
    if (!all_ok) {
        free(aux);
        free(counts);
        free(displs);
        MPI_Comm_free(&work_comm);
        return -1;
    }

    enum { TAG_LEFT = 10, TAG_RIGHT = 11 };
    double local_err = 0.0;
    heat_array[0] = 0.0;
    heat_array[num_pts + 1] = 0.0;

    for (size_t step = 0; step < ITER; ++step) {
        double left_value = 0.0, right_value = 0.0;
        MPI_Request requests[4];
        int nreq = 0;

        if (rank > 0) {
            MPI_Irecv(&left_value, 1, MPI_DOUBLE, rank - 1,
                      TAG_RIGHT, work_comm, &requests[nreq++]);
            MPI_Isend(&heat_array[begin], 1, MPI_DOUBLE, rank - 1,
                      TAG_LEFT, work_comm, &requests[nreq++]);
        }
        if (rank + 1 < active) {
            MPI_Irecv(&right_value, 1, MPI_DOUBLE, rank + 1,
                      TAG_LEFT, work_comm, &requests[nreq++]);
            MPI_Isend(&heat_array[end - 1], 1, MPI_DOUBLE, rank + 1,
                      TAG_RIGHT, work_comm, &requests[nreq++]);
        }

        for (size_t j = begin + 1; j + 1 < end; ++j) {
            update_point(aux, heat_array, j,
                         heat_array[j - 1], heat_array[j + 1],
                         alpha, dx, &local_err);
        }
        if (local_n > 1) {
            if (rank == 0)
                update_point(aux, heat_array, begin, 0.0,
                             heat_array[begin + 1], alpha, dx, &local_err);
            if (rank == active - 1)
                update_point(aux, heat_array, end - 1,
                             heat_array[end - 2], 0.0,
                             alpha, dx, &local_err);
        }

        if (nreq > 0)
            MPI_Waitall(nreq, requests, MPI_STATUSES_IGNORE);

        if (local_n == 1) {
            double left = rank == 0 ? 0.0 : left_value;
            double right = rank == active - 1 ? 0.0 : right_value;
            update_point(aux, heat_array, begin, left, right,
                         alpha, dx, &local_err);
        } else {
            if (rank > 0)
                update_point(aux, heat_array, begin,
                             left_value, heat_array[begin + 1],
                             alpha, dx, &local_err);
            if (rank + 1 < active)
                update_point(aux, heat_array, end - 1,
                             heat_array[end - 2], right_value,
                             alpha, dx, &local_err);
        }

        for (size_t j = begin; j < end; ++j)
            heat_array[j] = aux[j];
    }

    if (rank == 0) {
        for (int k = 0; k < active; ++k) {
            size_t kr = (size_t)k;
            counts[k] = (int)(q + (kr < s));
            displs[k] = (int)(1 + kr * q + (kr < s ? kr : s));
        }
    }

    MPI_Gatherv(rank == 0 ? MPI_IN_PLACE : &heat_array[begin],
                (int)local_n, MPI_DOUBLE,
                heat_array, counts, displs, MPI_DOUBLE, 0, work_comm);

    MPI_Reduce(&local_err, rank == 0 ? err : NULL, 1, MPI_DOUBLE,
               MPI_SUM, 0, work_comm);

    free(aux);
    free(counts);
    free(displs);
    MPI_Comm_free(&work_comm);
    return 0;
}
