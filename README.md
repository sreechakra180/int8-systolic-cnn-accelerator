# INT8 systolic-array CNN accelerator

<!-- demo:start -->
[![Watch the demo of INT8 Systolic CNN Accelerator](https://sreechakra180.github.io/project-videos/int8-systolic-cnn-accelerator/thumb.jpg)](https://sreechakra180.github.io/project-videos/int8-systolic-cnn-accelerator/)

**[Watch the video](https://sreechakra180.github.io/project-videos/int8-systolic-cnn-accelerator/)** (0:59, AI voice) · [Google Drive](https://drive.google.com/file/d/1RAtNeWishjmOf8Ph5V2-yUEoe1iFMQGM/view) · **[MP4 file](https://sreechakra180.github.io/project-videos/int8-systolic-cnn-accelerator/video.mp4)**
<!-- demo:end -->

An 8 x 8 output-stationary systolic array with bias, requantization, ReLU and max pooling in SystemVerilog. It runs a small
LeNet-style CNN on scikit-learn's handwritten digits, and every result is compared bit for bit with an integer Python model.

## Results
From `scripts/verify.py`; raw data in [results/](results/).

| Metric | Value |
|---|---|
| Test images through RTL (Verilator) | 360, held out from training |
| Result rows compared | 43,920, 0 mismatches |
| Accuracy: float / int8 model / RTL | 98.61 % / 98.61 % / 98.61 % |
| Random regression, Icarus and Verilator | 1,439 rows each, 0 mismatches |
| Injected bugs caught | 9 of 9 |
| Cycles per image | 754 |
| Multiplier utilization over the whole network | 49 % |
| Area, SKY130 typical, pre-layout | 0.593 mm^2, of which 53 % is the PE array |
| Setup / hold slack at 100 MHz, ideal wires | 0.84 ns / 0.32 ns (about 109 MHz) |
| Peak rate at 100 MHz | 6.4 GMAC/s (64 multipliers x clock) |

## Reproduce
```
docker build -t ece-hdl docker/hdl
python scripts/fetch_libs.py
python run_all_checks.py
```
`model/train.py` retrains the network (needs torch and scikit-learn). The trained weights are committed.

## Limits
- The testbench plays the role of the memory system and scheduler: it feeds tiles in the order chosen by `model/golden.py`.
  There is no on-chip SRAM, DMA or instruction decoder.
- Tiles do not overlap. Utilization is limited by short tiles (9 beats for the first layer), where fill and drain dominate.
- 8 x 8 digits are an easy data set. The accuracy shows that quantization and RTL are right, not that the network is strong.
- Timing has no wires or clock tree and uses the typical corner only. With 0.84 ns of margin, layout would probably
  need a slower clock or one more pipeline stage in the PE.
- The output has no back-pressure: the consumer must take one row per cycle.

Latest run of every check: [VERIFICATION_REPORT.md](VERIFICATION_REPORT.md).
