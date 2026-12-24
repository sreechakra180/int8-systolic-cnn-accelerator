// N-lane signed maximum over groups of four beats (2x2 max pooling, one lane per channel).
module maxpool4 #(
  parameter int N = 8
) (
  input  logic           clk,
  input  logic           rst_n,
  input  logic           in_valid,
  input  logic [N*8-1:0] in_data,
  output logic           out_valid,
  output logic [N*8-1:0] out_data
);
  logic [1:0] cnt;
  integer i;
  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) begin
      cnt       <= '0;
      out_valid <= 1'b0;
    end else begin
      out_valid <= in_valid && (cnt == 2'd3);
      if (in_valid) cnt <= cnt + 2'd1;
    end
  always_ff @(posedge clk)
    if (in_valid)
      for (i = 0; i < N; i = i + 1)
        if (cnt == 2'd0 || $signed(in_data[8*i +: 8]) > $signed(out_data[8*i +: 8]))
          out_data[8*i +: 8] <= in_data[8*i +: 8];
endmodule
