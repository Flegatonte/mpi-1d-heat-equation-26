#include "utils_1d.h"
#include <limits.h>

static inline void update_point(double *next, const double *current,
                                size_t j, double left, double right,
                                double alpha, double dx, double *local_err)
{
    next[j] = current[j] + alpha * (left - 2.0 * current[j] + right);
    *local_err += dx * fabs(next[j] - current[j]);
}

enum { SIDE_LEFT = 0, SIDE_RIGHT = 1 };
enum { TAG_LEFT = 10, TAG_RIGHT = 11 };

/*
 * Pubblica il valore del confine per l'iterazione 'next_step'.
 * Due slot per lato consentono a un invio di restare pendente
 * mentre viene preparato quello del passo temporale successivo.
 * Non inviamo lo stato finale: nessun rank lo riceverebbe.
 */
static inline void post_next_boundary(
    int side, size_t next_step, double value, int rank,
    MPI_Comm comm, double out_value[2][2], MPI_Request out_req[2][2])
{
    if (next_step >= ITER)
        return;

    int slot = (int)(next_step % 2);

    /* Il buffer non si puo' riutilizzare finche' l'invio precedente
       che lo utilizzava non e' concluso. */
    MPI_Wait(&out_req[side][slot], MPI_STATUS_IGNORE);
    out_value[side][slot] = value;

    int peer = side == SIDE_LEFT ? rank - 1 : rank + 1;
    int tag = side == SIDE_LEFT ? TAG_LEFT : TAG_RIGHT;

    MPI_Isend(&out_value[side][slot], 1, MPI_DOUBLE,
              peer, tag, comm, &out_req[side][slot]);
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

    double local_err = 0.0;
    heat_array[0] = 0.0;
    heat_array[num_pts + 1] = 0.0;

    /* Due valori scalari per lato: MPI_Isend non legge dagli array
       che sovrascriviamo alla fine di ogni iterazione. */
    double out_value[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
    MPI_Request out_req[2][2] = {
        {MPI_REQUEST_NULL, MPI_REQUEST_NULL},
        {MPI_REQUEST_NULL, MPI_REQUEST_NULL}
    };

    /* Granularita' del calcolo interno tra due controlli MPI.
       Questo parametro influenza l'overhead del polling. */
    const size_t CHUNK = 256;

    for (size_t step = 0; step < ITER; ++step) {
        double left_value = 0.0, right_value = 0.0;
        MPI_Request recv_req[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};

        int left_ready = (rank == 0);
        int right_ready = (rank == active - 1);
        int left_done = 0;
        int right_done = 0;

        /* Ogni ricezione riguarda la temperatura del passo 'step'. */
        if (rank > 0)
            MPI_Irecv(&left_value, 1, MPI_DOUBLE, rank - 1,
                      TAG_RIGHT, work_comm, &recv_req[SIDE_LEFT]);
        if (rank + 1 < active)
            MPI_Irecv(&right_value, 1, MPI_DOUBLE, rank + 1,
                      TAG_LEFT, work_comm, &recv_req[SIDE_RIGHT]);

        /* Solo alla prima iterazione si invia esplicitamente lo stato 0.
           Gli stati successivi vengono inviati appena calcolati. */
        if (step == 0) {
            if (rank > 0)
                post_next_boundary(SIDE_LEFT, 0, heat_array[begin],
                                   rank, work_comm, out_value, out_req);
            if (rank + 1 < active)
                post_next_boundary(SIDE_RIGHT, 0, heat_array[end - 1],
                                   rank, work_comm, out_value, out_req);
        }

        /* Confini fisici: si possono calcolare senza ricevere messaggi. */
        if (local_n > 1) {
            if (left_ready) {
                update_point(aux, heat_array, begin, 0.0,
                             heat_array[begin + 1], alpha, dx, &local_err);
                left_done = 1;
            }
            if (right_ready) {
                update_point(aux, heat_array, end - 1,
                             heat_array[end - 2], 0.0, alpha, dx, &local_err);
                right_done = 1;
            }
        } else if (left_ready && right_ready) {
            /* Un solo punto e un solo rank attivo. */
            update_point(aux, heat_array, begin, 0.0, 0.0,
                         alpha, dx, &local_err);
            left_done = right_done = 1;
        }

        size_t j = begin + 1;
        size_t interior_end = local_n > 1 ? end - 1 : begin + 1;

        while (j < interior_end || !left_done || !right_done) {
            /* Se resta calcolo indipendente, controllo senza bloccare.
               Se e' finito, aspetto almeno una ricezione mancante. */
            if (!left_ready || !right_ready) {
                int nfinished = 0;
                int indices[2] = {-1, -1};

                if (j < interior_end)
                    MPI_Testsome(2, recv_req, &nfinished,
                                 indices, MPI_STATUSES_IGNORE);
                else
                    MPI_Waitsome(2, recv_req, &nfinished,
                                 indices, MPI_STATUSES_IGNORE);

                if (nfinished != MPI_UNDEFINED) {
                    for (int i = 0; i < nfinished; ++i) {
                        if (indices[i] == SIDE_LEFT)
                            left_ready = 1;
                        else if (indices[i] == SIDE_RIGHT)
                            right_ready = 1;
                    }
                }
            }

            /* Un blocco di un punto richiede entrambi i lati insieme. */
            if (local_n == 1) {
                if (!left_done && left_ready && right_ready) {
                    double left = rank == 0 ? 0.0 : left_value;
                    double right = rank == active - 1 ? 0.0 : right_value;
                    update_point(aux, heat_array, begin, left, right,
                                 alpha, dx, &local_err);
                    left_done = right_done = 1;
                    if (rank > 0)
                        post_next_boundary(SIDE_LEFT, step + 1, aux[begin],
                                           rank, work_comm, out_value, out_req);
                    if (rank + 1 < active)
                        post_next_boundary(SIDE_RIGHT, step + 1, aux[begin],
                                           rank, work_comm, out_value, out_req);
                }
            } else {
                /* Ogni lato viene aggiornato e inviato autonomamente. */
                if (left_ready && !left_done) {
                    update_point(aux, heat_array, begin,
                                 left_value, heat_array[begin + 1],
                                 alpha, dx, &local_err);
                    left_done = 1;
                    post_next_boundary(SIDE_LEFT, step + 1, aux[begin],
                                       rank, work_comm, out_value, out_req);
                }
                if (right_ready && !right_done) {
                    update_point(aux, heat_array, end - 1,
                                 heat_array[end - 2], right_value,
                                 alpha, dx, &local_err);
                    right_done = 1;
                    post_next_boundary(SIDE_RIGHT, step + 1, aux[end - 1],
                                       rank, work_comm, out_value, out_req);
                }
            }

            /* Solo dopo aver servito i confini gia' pronti, calcola
               un piccolo gruppo di punti interni. */
            size_t stop = interior_end;
            if (j < interior_end && interior_end - j > CHUNK)
                stop = j + CHUNK;
            for (; j < stop; ++j)
                update_point(aux, heat_array, j,
                             heat_array[j - 1], heat_array[j + 1],
                             alpha, dx, &local_err);
        }

        /* Nessun invio legge heat_array: i valori inviati sono scalari.
           Le due ricezioni del passo corrente sono gia' concluse. */
        for (size_t k = begin; k < end; ++k)
            heat_array[k] = aux[k];
    }

    /* Gli ultimi invii utili riguardano lo stato ITER-1.
       Quelli per lo stato ITER non vengono mai pubblicati. */
    for (int side = 0; side < 2; ++side)
        for (int slot = 0; slot < 2; ++slot)
            MPI_Wait(&out_req[side][slot], MPI_STATUS_IGNORE);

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

    MPI_Reduce(&local_err, rank == 0 ? err : NULL,
               1, MPI_DOUBLE, MPI_SUM, 0, work_comm);

    free(aux);
    free(counts);
    free(displs);
    MPI_Comm_free(&work_comm);
    return 0;
}
