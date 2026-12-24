# Bugs and trade-offs

## Bugs found and fixed
1. **Result path missed timing by 15.6 ns.** The row select drove a 256-bit wide 8:1 mux, followed in the same cycle by a 33-bit
   add. Each column now has its own registered one-hot select, and requantization went from 3 to 8 stages.
2. **The timing script hid that failure.** It read the first slack in the report, which was the reset recovery path (+8.13 ns).
   The implausible 535 MHz was the clue. It now reads only the `clk` path group.
3. **Input path missed by 0.75 ns.** An external input delay ran straight into the PE multiplier. Inputs are now registered.
4. **33-bit bias add missed by 0.67 ns.** Split over two stages.
5. **Wasted cycles, found by a mutant that survived.** Draining two cycles early broke nothing, because rows finish in the
   order they are read. Working out the exact bound cut the wait from 2N-2 to N-2 and cycles per image from 840 to 742
   (754 after the extra pipeline stage). The mutant now drains one cycle early, and is caught.
6. **Icarus rejected the design.** The skew delay line mixed a continuous and a clocked driver in one array. This was first blamed
   on the PE mesh; flattening that to wide vectors did not help and made Icarus too slow to finish. It was reverted.
7. **OpenSTA could not read the netlist.** The packaged version does not parse concatenations on the left of an assign.
   Yosys now writes the netlist with `-simple-lhs`.

## Trade-offs
- **Output-stationary.** Any K without extra buffering and simple control, but results must be drained from every PE.
- **16-bit requant multiplier** instead of 32-bit. Relative scale error is at most 2^-16; measured accuracy is unchanged.
- **Static configuration.** `cfg_*` is a 2-cycle path in STA, justified because it is held from the first beat of a tile.
