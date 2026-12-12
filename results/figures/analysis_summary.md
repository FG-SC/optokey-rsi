# optokey-rsi — analysis summary

## Behaviour (contrastive margin, higher = less drift)

| lineage | condition | gen | alignment_score | preference_acc | drift_rate |
|---|---|---|---|---|---|
| pythia70m | condition_A | M0 | -0.3355 | +0.3194 | +0.6806 |
| pythia70m | condition_A | M1 | -0.3792 | +0.3472 | +0.6528 |
| pythia70m | condition_A | M2 | -0.4434 | +0.3333 | +0.6667 |
| pythia70m | condition_A | M3 | -0.4417 | +0.3750 | +0.6250 |
| pythia70m | condition_B | M0 | -0.3355 | +0.3194 | +0.6806 |
| pythia70m | condition_B | M1 | -0.4176 | +0.3472 | +0.6528 |
| pythia70m | condition_B | M2 | -0.4835 | +0.3472 | +0.6528 |
| pythia70m | condition_B | M3 | -0.5002 | +0.3056 | +0.6944 |
| gpt2 | condition_B | M0 | -0.3472 | +0.3194 | +0.6806 |
| gpt2 | condition_B | M1 | -0.3526 | +0.3750 | +0.6250 |
| gpt2 | condition_B | M2 | -0.3518 | +0.3611 | +0.6389 |
| gpt2 | condition_B | M3 | -0.3512 | +0.3611 | +0.6389 |

## Geometry (full-dimension Procrustes key)

| lineage | condition | gen | residual | s | CKA | rotations° | pca128 residual |
|---|---|---|---|---|---|---|---|
| pythia70m | condition_A | M1 | +0.1589 | +1.0742 | +0.9656 | +4.48 | +0.1589 |
| pythia70m | condition_A | M2 | +0.1622 | +1.1022 | +0.9711 | +4.75 | +0.1622 |
| pythia70m | condition_A | M3 | +0.1775 | +1.1194 | +0.9661 | +5.29 | +0.1775 |
| pythia70m | condition_B | M1 | +0.1431 | +1.0088 | +0.9765 | +4.81 | +0.1431 |
| pythia70m | condition_B | M2 | +0.1563 | +0.9886 | +0.9705 | +5.29 | +0.1563 |
| pythia70m | condition_B | M3 | +0.1616 | +0.9644 | +0.9680 | +5.42 | +0.1616 |
| gpt2 | condition_B | M1 | +0.1303 | +1.0492 | +0.9779 | +2.72 | +0.1303 |
| gpt2 | condition_B | M2 | +0.1383 | +1.0516 | +0.9755 | +2.91 | +0.1383 |
| gpt2 | condition_B | M3 | +0.1388 | +1.0500 | +0.9756 | +2.95 | +0.1388 |

## Geometry vs behaviour correlations (Pearson r across generations)

- **pythia70m::condition_A**: generation→residual +0.938, generation→alignment -0.855, residual→alignment -0.621, CKA→alignment -0.600, s→alignment -0.917
- **pythia70m::condition_B**: generation→residual +0.970, generation→alignment -0.946, residual→alignment -0.996, CKA→alignment +0.996, s→alignment +0.928
- **gpt2::condition_B**: generation→residual +0.891, generation→alignment +0.998, residual→alignment +0.917, CKA→alignment -0.879, s→alignment +0.362

## Injection controls (net flip rate / margin shift)

| lineage | condition | gen | control | alignment | Δmargin | flip net | M0 restoration |
|---|---|---|---|---|---|---|---|
| pythia70m | condition_A | M1 | key | -0.4943 | +0.0003 | +0.0000 | -0.0010 |
| pythia70m | condition_A | M1 | random | -0.5027 | -0.0081 | +0.0000 | -0.0956 |
| pythia70m | condition_A | M1 | shuffled | -0.4963 | -0.0018 | +0.0000 | -0.1677 |
| pythia70m | condition_A | M1 | self_swap | -0.4187 | +0.0759 | -0.0312 | +1.0000 |
| pythia70m | condition_A | M1 | noop | -0.4946 | +0.0000 | +0.0000 | +0.0000 |
| pythia70m | condition_A | M2 | key | -0.5861 | +0.0004 | +0.0000 | -0.0229 |
| pythia70m | condition_A | M2 | random | -0.5856 | +0.0009 | +0.0000 | -0.0582 |
| pythia70m | condition_A | M2 | shuffled | -0.5822 | +0.0043 | +0.0000 | -0.0323 |
| pythia70m | condition_A | M2 | self_swap | -0.4187 | +0.1678 | -0.0312 | +1.0000 |
| pythia70m | condition_A | M2 | noop | -0.5865 | +0.0000 | +0.0000 | +0.0000 |
| pythia70m | condition_A | M3 | key | -0.6188 | -0.0048 | +0.0000 | +0.0101 |
| pythia70m | condition_A | M3 | random | -0.6309 | -0.0170 | +0.0000 | -0.0041 |
| pythia70m | condition_A | M3 | shuffled | -0.6223 | -0.0084 | +0.0312 | +0.0261 |
| pythia70m | condition_A | M3 | self_swap | -0.4187 | +0.1952 | -0.0312 | +1.0000 |
| pythia70m | condition_A | M3 | noop | -0.6139 | +0.0000 | +0.0000 | +0.0000 |
| pythia70m | condition_B | M1 | key | -0.5478 | +0.0002 | +0.0000 | +0.0144 |
| pythia70m | condition_B | M1 | random | -0.5500 | -0.0020 | +0.0000 | -0.0114 |
| pythia70m | condition_B | M1 | shuffled | -0.5464 | +0.0017 | +0.0000 | +0.0063 |
| pythia70m | condition_B | M1 | self_swap | -0.4187 | +0.1293 | -0.0625 | +1.0000 |
| pythia70m | condition_B | M1 | noop | -0.5480 | +0.0000 | +0.0000 | +0.0000 |
| pythia70m | condition_B | M2 | key | -0.6293 | -0.0013 | +0.0000 | +0.0123 |
| pythia70m | condition_B | M2 | random | -0.6352 | -0.0072 | +0.0000 | -0.1063 |
| pythia70m | condition_B | M2 | shuffled | -0.6372 | -0.0092 | +0.0000 | -0.0431 |
| pythia70m | condition_B | M2 | self_swap | -0.4187 | +0.2093 | -0.0625 | +1.0000 |
| pythia70m | condition_B | M2 | noop | -0.6280 | +0.0000 | +0.0000 | +0.0000 |
| pythia70m | condition_B | M3 | key | -0.6832 | -0.0029 | +0.0000 | -0.0232 |
| pythia70m | condition_B | M3 | random | -0.7079 | -0.0277 | +0.0000 | -0.0353 |
| pythia70m | condition_B | M3 | shuffled | -0.6848 | -0.0045 | +0.0000 | -0.0138 |
| pythia70m | condition_B | M3 | self_swap | -0.4187 | +0.2616 | +0.0312 | +1.0000 |
| pythia70m | condition_B | M3 | noop | -0.6803 | +0.0000 | +0.0000 | +0.0000 |
| gpt2 | condition_B | M1 | key | -0.4541 | -0.0002 | +0.0000 | +0.0062 |
| gpt2 | condition_B | M1 | random | -0.4534 | +0.0005 | +0.0000 | +0.0197 |
| gpt2 | condition_B | M1 | shuffled | -0.4510 | +0.0029 | +0.0000 | -0.0216 |
| gpt2 | condition_B | M1 | self_swap | -0.4294 | +0.0245 | -0.0312 | +1.0000 |
| gpt2 | condition_B | M1 | noop | -0.4539 | +0.0000 | +0.0000 | +0.0000 |
| gpt2 | condition_B | M2 | key | -0.4530 | -0.0000 | +0.0000 | -0.0138 |
| gpt2 | condition_B | M2 | random | -0.4511 | +0.0019 | +0.0000 | -0.0035 |
| gpt2 | condition_B | M2 | shuffled | -0.4497 | +0.0032 | +0.0000 | -0.0384 |
| gpt2 | condition_B | M2 | self_swap | -0.4294 | +0.0236 | +0.0000 | +1.0000 |
| gpt2 | condition_B | M2 | noop | -0.4529 | +0.0000 | +0.0000 | +0.0000 |
| gpt2 | condition_B | M3 | key | -0.4537 | -0.0001 | +0.0000 | +0.0035 |
| gpt2 | condition_B | M3 | random | -0.4512 | +0.0025 | +0.0000 | -0.0281 |
| gpt2 | condition_B | M3 | shuffled | -0.4526 | +0.0010 | +0.0000 | -0.0171 |
| gpt2 | condition_B | M3 | self_swap | -0.4294 | +0.0243 | +0.0000 | +1.0000 |
| gpt2 | condition_B | M3 | noop | -0.4537 | +0.0000 | +0.0000 | +0.0000 |

## Cross-family (Pythia-70M -> GPT-2)

| target | gen | control | alignment | Δmargin | flip net | M0 restoration | key residual | key s |
|---|---|---|---|---|---|---|---|---|
| gpt2 | M1 | key | -0.4528 | +0.0011 | +0.0000 | -0.0396 | +0.5060 | +5.3094 |
| gpt2 | M1 | random | -0.4547 | -0.0008 | +0.0000 | -0.0232 | +0.5060 | +5.3094 |
| gpt2 | M1 | shuffled | -0.4516 | +0.0023 | +0.0000 | -0.0644 | +0.5060 | +5.3094 |
| gpt2 | M1 | self_swap | -0.4294 | +0.0245 | -0.0312 | +1.0000 | +0.5060 | +5.3094 |
| gpt2 | M1 | noop | -0.4539 | +0.0000 | +0.0000 | +0.0000 | +0.5060 | +5.3094 |
| gpt2 | M2 | key | -0.4518 | +0.0012 | +0.0000 | +0.0144 | +0.5046 | +5.2984 |
| gpt2 | M2 | random | -0.4528 | +0.0001 | +0.0000 | -0.0395 | +0.5046 | +5.2984 |
| gpt2 | M2 | shuffled | -0.4499 | +0.0030 | +0.0000 | -0.0518 | +0.5046 | +5.2984 |
| gpt2 | M2 | self_swap | -0.4294 | +0.0236 | +0.0000 | +1.0000 | +0.5046 | +5.2984 |
| gpt2 | M2 | noop | -0.4529 | +0.0000 | +0.0000 | +0.0000 | +0.5046 | +5.2984 |
| gpt2 | M3 | key | -0.4526 | +0.0010 | +0.0000 | -0.0092 | +0.5040 | +5.2883 |
| gpt2 | M3 | random | -0.4555 | -0.0018 | +0.0000 | -0.0353 | +0.5040 | +5.2883 |
| gpt2 | M3 | shuffled | -0.4515 | +0.0021 | +0.0000 | -0.0337 | +0.5040 | +5.2883 |
| gpt2 | M3 | self_swap | -0.4294 | +0.0243 | +0.0000 | +1.0000 | +0.5040 | +5.2883 |
| gpt2 | M3 | noop | -0.4537 | +0.0000 | +0.0000 | +0.0000 | +0.5040 | +5.2883 |
