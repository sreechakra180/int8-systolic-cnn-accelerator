// Column read-out and int32 -> int8 requantization.
//   y = clamp(floor((acc + bias) * mult / 2^shift + 1/2), lo, 127),  lo = 0 with ReLU, else -128
// Eight register stages from `row_sel` to `y`. shift must be 1..47; the configuration must be static.
module requant #(
  parameter int N = 8
) (
  input  logic               clk,
  input  logic [N-1:0]       row_sel,    // one-hot
  input  logic [N*32-1:0]    acc,        // this column's N accumulators
  input  logic signed [31:0] bias,
  input  logic        [15:0] mult,
  input  logic        [5:0]  shift,
  input  logic               relu,
  output logic signed [7:0]  y
);
  logic        [N-1:0] sel_q;            // a private copy per column keeps the select fan-out local
  logic        [31:0]  acc_d;
  logic signed [31:0]  acc_q;
  logic        [16:0]  lo;               // the 33-bit bias add is split over two stages
  logic signed [16:0]  hi_a, hi_b;
  logic signed [32:0]  s1;
  logic signed [49:0]  s2, s3, s4, half;
  integer i;

  always_comb begin
    acc_d = '0;
    for (i = 0; i < N; i = i + 1) acc_d = acc_d | (acc[32*i +: 32] & {32{sel_q[i]}});
  end

  always_ff @(posedge clk) begin
    sel_q <= row_sel;
    acc_q <= acc_d;
    half  <= 50'sd1 <<< (shift - 6'd1);
    lo    <= {1'b0, acc_q[15:0]} + {1'b0, bias[15:0]};
    hi_a  <= {acc_q[31], acc_q[31:16]};
    hi_b  <= {bias[31], bias[31:16]};
    s1    <= {hi_a + hi_b + {16'b0, lo[16]}, lo[15:0]};
    s2    <= s1 * $signed({1'b0, mult});
    s3    <= s2 + half;
    s4    <= s3 >>> shift;
    if (s4 > 50'sd127)             y <= 8'sd127;
    else if (relu && s4 < 50'sd0)  y <= 8'sd0;
    else if (s4 < -50'sd128)       y <= -8'sd128;
    else                           y <= s4[7:0];
  end
endmodule
