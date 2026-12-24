// N x N output-stationary systolic matrix multiply with per-column requantization.
// Beat k of a tile carries column k of A (one element per row) and row k of B (one per column).
// After the last beat the N result rows come out one per cycle. Result row i, column j = requant(sum_k A[i][k]*B[k][j]).
module systolic_accel #(
  parameter int N = 8
) (
  input  logic            clk,
  input  logic            rst_n,
  // per-column post-processing, stable from the first beat of a tile until its last result row
  input  logic            cfg_relu,
  input  logic [N*32-1:0] cfg_bias,
  input  logic [N*16-1:0] cfg_mult,
  input  logic [N*6-1:0]  cfg_shift,
  // tile stream
  input  logic            in_valid,
  output logic            in_ready,
  input  logic            in_last,
  input  logic [N*8-1:0]  in_a,
  input  logic [N*8-1:0]  in_b,
  // result rows; the consumer must always be ready
  output logic            out_valid,
  output logic [N*8-1:0]  out_data
);
  localparam int LW = $clog2(N);
  localparam int RW = $clog2(N);

  // Rows are read one per cycle, in the same order in which they finish, so draining can start before the
  // array has settled. Cycle count: last beat taken in t; PE(i, N-1) final in t+N+1+i; row i read in D+i+1,
  // where D is the first DRAIN cycle. That needs D >= t+N, i.e. a wait count of N-2.
  typedef enum logic [1:0] {LOAD, SETTLE, DRAIN} state_t;
  state_t        state;
  logic [LW-1:0] wait_cnt;
  logic [RW-1:0] row;
  logic [N-1:0]  row_sel;
  logic          first, take;
  logic [7:0]    v_pipe;                 // matches the eight stages in requant

  assign in_ready  = (state == LOAD);
  assign row_sel   = N'(1) << row;
  assign take      = in_valid && in_ready;
  assign out_valid = v_pipe[7];

  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) begin
      state    <= LOAD;
      first    <= 1'b1;
      wait_cnt <= '0;
      row      <= '0;
      v_pipe   <= '0;
    end else begin
      v_pipe <= {v_pipe[6:0], state == DRAIN};
      case (state)
        LOAD: if (take) begin
          first <= in_last;
          if (in_last) begin state <= SETTLE; wait_cnt <= LW'(N - 2); end
        end
        SETTLE: if (wait_cnt == '0) begin state <= DRAIN; row <= '0; end
                else wait_cnt <= wait_cnt - LW'(1);
        DRAIN: begin
          row <= row + RW'(1);
          if (row == RW'(N - 1)) state <= LOAD;
        end
        default: state <= LOAD;
      endcase
    end

  // PE mesh. a, v and first enter row i at column 0; b enters column j at row 0.
  // Per-PE array elements, not one wide vector: Icarus re-evaluates every reader of a vector on any bit change.
  wire signed [7:0]  a_w [0:N-1][0:N];
  wire signed [7:0]  b_w [0:N][0:N-1];
  wire               v_w [0:N-1][0:N];
  wire               f_w [0:N-1][0:N];
  wire signed [31:0] acc [0:N-1][0:N-1];

  genvar i, j;
  generate
    for (i = 0; i < N; i = i + 1) begin : g_skew
      // input register, then row i and column i are both delayed by i more cycles
      wire [17:0] sk_in = {take, first, in_a[8*i +: 8], in_b[8*i +: 8]};
      logic [18*(i+1)-1:0] dl;
      always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) dl <= '0;
        else        dl <= (18*(i+1))'({dl, sk_in});
      assign {v_w[i][0], f_w[i][0], a_w[i][0], b_w[0][i]} = dl[18*i +: 18];
    end
    for (i = 0; i < N; i = i + 1) begin : g_row
      for (j = 0; j < N; j = j + 1) begin : g_col
        pe u_pe (.clk(clk), .rst_n(rst_n),
                 .v_in(v_w[i][j]), .first_in(f_w[i][j]), .a_in(a_w[i][j]), .b_in(b_w[i][j]),
                 .v_out(v_w[i][j+1]), .first_out(f_w[i][j+1]), .a_out(a_w[i][j+1]), .b_out(b_w[i+1][j]),
                 .acc(acc[i][j]));
      end
    end
    for (j = 0; j < N; j = j + 1) begin : g_post
      wire [N*32-1:0] col;
      for (i = 0; i < N; i = i + 1) begin : g_col_acc
        assign col[32*i +: 32] = acc[i][j];
      end
      requant #(.N(N)) u_rq (.clk(clk), .row_sel(row_sel), .acc(col), .bias(cfg_bias[32*j +: 32]),
                    .mult(cfg_mult[16*j +: 16]), .shift(cfg_shift[6*j +: 6]), .relu(cfg_relu), .y(out_data[8*j +: 8]));
    end
  endgenerate
endmodule
