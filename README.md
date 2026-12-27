**MPI 1D Heat Equation Solver**

*Communication-avoiding stencil computation in distributed memory.*

A C/MPI implementation of an explicit one-dimensional heat equation solver, developed for a graduate-level parallel computing assignment. The main optimization is temporal blocking: exchanging a wider halo allows each process to advance several time steps locally before communicating again.

**C · MPI · Distributed memory · Stencil computation · Temporal blocking**

---

**Problem formulation**

The solver evolves an initial temperature distribution over 20,000 iterations on a one-dimensional grid. The prescribed update for each interior point is:

```text
u[i] at t+1 = 0.5 * (u[i-1] at t + u[i+1] at t)
```

The two physical boundaries remain fixed at zero. The solver must return the final distribution and the accumulated, spatially weighted absolute change across time steps to rank 0.

**Parallel implementation**

The implementation in [student.c](student.c) partitions the interior grid into contiguous, approximately equal-sized subdomains.

```text
Rank 0           Rank 1           Rank 2
[local points]   [local points]   [local points]
          <----->          <----->
           halos            halos

Each rank:
  exchange h boundary points
  advance h time steps on a shrinking halo
  repeat
                 |
                 v
       gather final distribution
       reduce cumulative error
```

| Technique | Implementation |
| :--- | :--- |
| Domain decomposition | Quotient/remainder partitioning balances grid points across ranks. An active communicator excludes ranks without interior points. |
| Halo exchange | Non-blocking `MPI_Irecv` and `MPI_Isend` exchange boundary data with adjacent ranks; `MPI_Waitall` completes communication before the stencil update. |
| Temporal blocking | A configurable block depth permits multiple local time steps per halo exchange. Extra halo computation shrinks by one point per step. |
| Double buffering | Two reusable local arrays preserve the previous time step while writing the next. |
| Compute kernel | Four-way manual loop unrolling and separate error accumulators reduce loop and accumulation dependencies. |
| Result assembly | `MPI_Gatherv` reconstructs unequal-sized subdomains; `MPI_Reduce` combines the local error sums. |
| Allocation checks | A collective check handles local allocation failures consistently inside the active communicator. |

The default temporal block depth is 128, bounded by the smallest active subdomain and the remaining number of iterations.

**Performance considerations**

A one-step stencil normally requires a halo exchange at each iteration. With a block depth of h, the implementation performs approximately ceil(T/h) exchanges instead of T, while exchanging wider halos and recomputing some neighboring points. The benefit depends on latency, bandwidth, rank count and subdomain size.

The approach reduces communication frequency, not necessarily total communication volume. The non-blocking operations are completed before computation; communication/computation overlap is not claimed. The supplied driver also reads the full initial grid on every rank, so distributed input loading is outside the scope of this implementation.

**Build and run**

Requirements: a C compiler with MPI support (e.g. Open MPI or MPICH), Make and Python 3 for the supplied tests.

```bash
make
make test
make test FULL=1
MPIEXEC="mpirun -np 2" make test
```

The executable accepts the number of interior points, input path and output path:

```bash
mpirun -np 4 ./ex01.app <num_pts> <input_file> <output_file>
```

To explore the communication/computation trade-off, rebuild with a different temporal block size:

```bash
make clean
make CPPFLAGS="-DHEAT_TIME_BLOCK=32"
```

The supplied Makefile defaults to `-O2`; additional build options can be set in [student.mk](student.mk). Use `make clean` before rebuilding with different command-line flags.

**Validation and benchmarking**

The provided regression suite compares the numerical output against supplied fixtures. Test several rank counts, including non-divisible domain sizes, before measuring performance. The driver reports elapsed solver time using the maximum across MPI ranks.

For a reproducible scaling study, compare identical inputs and compiler settings across rank counts and report hardware, MPI implementation, block depth, wall-clock time, speedup and parallel efficiency. The current README documents the algorithm and benchmark procedure; it does not assert an unverified speedup or independently validated test result.

**Academic context and attribution**

Student implementation: **Gloria Fiammengo** · MSc Computer Science, Sapienza University of Rome · 2026.

The original assignment is the **PlumJuice Heat Equation Challenge**, prepared by [PlumJuice](https://plum-juice-project.github.io/plum-io/) for a hackathon and adapted for coursework.

The assignment permits changes to `student.c` and `student.mk` only. The supplied driver, header, Makefile, test fixtures and expected outputs remain part of the teaching framework.

**License:** [MIT License](LICENSE) — Copyright (c) 2025 PlumJuice. The original copyright and permission notice are retained. The educational scaffold is not presented as the student's original work.
