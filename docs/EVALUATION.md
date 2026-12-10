# V3 evaluation

## Local playing strength against Stockfish 18

The local matches used the V3 EMA checkpoint with INT8 TensorRT. Each budget combination used 32 openings with reversed colors for 64 games. NeuroChess used batch size 32, `--q-prior-beta 2`, and a 32,768-entry cache. Stockfish 18 used one thread, a 64 MB hash, and full strength.

| NeuroChess simulations per move | Stockfish 18 nodes per move | NeuroChess score |
|---:|---:|---:|
| 2,048 | 1,000 | 90.6% |
| 2,048 | 2,000 | 87.5% |
| 2,048 | 4,000 | 70.3% |
| 2,048 | 8,000 | 44.5% |
| 4,096 | 16,000 | 30.5% |
| 4,096 | 64,000 | 26.6% |
| 8,192 | 64,000 | 24.2% |

At 2,048 simulations, linear interpolation of match score against log Stockfish nodes puts the 50% crossover at **6,906 nodes per move**. For the higher simulation budgets, the lowest tested Stockfish budget already yielded a score below 50%. Assuming score decreases as the opponent budget increases, the observed upper bounds are **16,000 nodes** at 4,096 simulations and **64,000 nodes** at 8,192 simulations.

## Calibrated reference

At 4,096 simulations versus 16,000 Stockfish nodes, the external series scored 57.8% and the local series scored 30.5%. Converting both scores to Elo differences with `400 × log10(score / (1 − score))` gives a local-minus-external offset of **−198.1 Elo**. Applying that fixed offset to the completed external 8,192-simulation games gives:

| Stockfish nodes per move | External score | Score after calibration |
|---:|---:|---:|
| 16,000 | 60.2% | 32.6% |
| 32,000 | 46.1% | 21.5% |

Applying that fixed offset to the completed external 8,192-simulation games gives a **reference upper bound of 16,000 nodes** at 8,192 simulations. This single-anchor adjustment combines differences in opponent version, openings, and runtime. Its use at 8,192 simulations assumes the offset carries across budgets. The local match results above supply the measured points and local bounds.
