// Output-stationary processing element: accumulates a*b in place, forwards a right and b down.
module pe (
  input  logic               clk,
  input  logic               rst_n,
  input  logic               v_in,       // travels with a
  input  logic               first_in,
  input  logic signed [7:0]  a_in,
  input  logic signed [7:0]  b_in,
  output logic               v_out,
  output logic               first_out,
  output logic signed [7:0]  a_out,
  output logic signed [7:0]  b_out,
  output logic signed [31:0] acc
);
  logic signed [15:0] prod;
  assign prod = a_in * b_in;             // |prod| <= 2^14, so 2^16 terms still fit in 32 bits

  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) v_out <= 1'b0;
    else        v_out <= v_in;

  always_ff @(posedge clk) begin
    first_out <= first_in;
    a_out     <= a_in;
    b_out     <= b_in;
    if (v_in) acc <= (first_in ? 32'sd0 : acc) + {{16{prod[15]}}, prod};
  end
endmodule
