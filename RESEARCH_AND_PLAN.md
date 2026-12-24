# INT8 systolic CNN accelerator: research and plan

## Problem
CNN inference is mostly INT8 matrix multiplication. A systolic array reuses each value read from memory across a row or
column of multipliers, which cuts memory traffic, usually the dominant energy cost.

## Background
- Jacob et al., integer-arithmetic-only inference ([arXiv 1712.05877](https://arxiv.org/pdf/1712.05877)): requantize with a
  fixed-point multiplier and a shift, `M = S1 * S2 / S3`.
- [gemmlowp quantization notes](https://github.com/google/gemmlowp/blob/21db82382cf922071a73d6bf75c93aa31fbb957f/doc/quantization.md):
  mantissa and right-shift form, and why the rounding rule must be specified exactly.
- Array types: output-stationary keeps partial sums in place (used here); weight-stationary keeps weights in place.

## Equations
- Tile: `C[i][j] = sum_k A[i][k] B[k][j]`, K beats for any K up to 2^16.
- Requantize: `y = clamp(floor((C + bias) * mult / 2^shift + 1/2), lo, 127)`: ties round toward plus infinity.
- Accumulator bound: `K * 2^14 < 2^31` for K <= 2^16, so it cannot overflow before the bias is added.

## Architecture
```
A rows --> [input reg + skew i] --> PE(0,0) -> PE(0,1) -> ...      PE: acc += a*b, pass a right, b down
B cols --> [input reg + skew j] ----^ (top)
acc column --> one-hot row select --> bias (2 stages) --> x mult --> round --> shift --> clamp/ReLU --> int8 row
2x2 max pool: separate 8-lane unit. Convolutions are scheduled as matrix multiplies over 3x3 windows.
```
Network: conv 8@3x3, ReLU, pool, conv 16@3x3, ReLU, pool, FC 10, on 8x8 digit images. 23,680 MACs per image.

## Failure modes
Signed corner -128 x -128, rounding of exact ties, saturation, input gaps being counted as data, draining before a row
is finished, and high fan-out selects on the result path.

## Pass/fail criteria
1. Lint clean.
2. Random regression with input gaps: bit-exact in Icarus and Verilator, with both saturation ends and zero reached.
3. Full 360-image test set through RTL: every result row and every predicted class equal to the integer model.
4. Every mutant caught.
5. Setup and hold met at 100 MHz with ideal wires, SKY130 typical corner.
