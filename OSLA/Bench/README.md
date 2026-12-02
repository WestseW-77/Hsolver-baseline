# geqrf_db Bench

`geqrf_db_bench` is a standalone benchmark for the `geqrf_db` path.
It always prints both:
- TSQR path (`oslaSgeqrfDb`)
- cuSOLVER reference path (`cusolverDnSgeqrf`, plus `orgqr` when `--with-q`)

It supports:
- `--with-q` / `--no-q`: benchmark factorization with or without explicit `Q` generation.
- `--panel-backend tsqr|cusolver`: choose panel factorization backend inside
  the same `geqrf_db` flow (`OSLA_GEQRF_DB_PANEL_BACKEND`).
- TSQR first stage uses `OSLA_GEQRF_TIMING` stage totals (`tsqr/wy/update`) and does
  not use end-to-end `geqrf_db` event timing.

## Build

```bash
cmake -S . -B build
cmake --build build --target geqrf_db_bench -j
```

## Examples

Factorization only:

```bash
./build/Bench/geqrf_db_bench --m 16384 --n 16384 --nb 1024 --b 32 --no-q --panel-backend tsqr
```

Factorization + explicit Q:

```bash
./build/Bench/geqrf_db_bench --m 16384 --n 16384 --nb 1024 --b 32 --with-q --panel-backend cusolver
```
