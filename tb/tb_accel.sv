// Replays an operation list and logs every result row. Expected values stay in Python.
`timescale 1ns/1ps
module tb_accel;
  localparam int N = 8;
  logic clk = 0, rst_n = 0;
  always #5 clk = ~clk;
  logic            cfg_relu = 0, in_valid = 0, in_ready, in_last = 0, out_valid, p_valid = 0, p_out_valid;
  logic [N*32-1:0] cfg_bias = 0;
  logic [N*16-1:0] cfg_mult = 0;
  logic [N*6-1:0]  cfg_shift = 0;
  logic [N*8-1:0]  in_a = 0, in_b = 0, out_data, p_data = 0, p_out;
  systolic_accel #(.N(N)) dut (.*);
  maxpool4 #(.N(N)) pool (.clk(clk), .rst_n(rst_n), .in_valid(p_valid), .in_data(p_data),
                          .out_valid(p_out_valid), .out_data(p_out));

  integer fi, fo, code, kind, k, n, relu, gaps, c, rows, want, cycles, macs, b, m, s;
  logic [63:0] ra, rb;
  logic [31:0] lfsr = 32'hC0FF_EE11;
  always @(posedge clk) begin
    lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
    if (rst_n) cycles <= cycles + 1;
    if (out_valid)   begin $fwrite(fo, "%h\n", out_data); rows = rows + 1; end
    if (p_out_valid) begin $fwrite(fo, "%h\n", p_out);    rows = rows + 1; end
  end

  initial begin
    cycles = 0; rows = 0; want = 0; macs = 0;
    fi = $fopen("ops.txt", "r"); fo = $fopen("out.txt", "w");
    if (fi == 0) $fatal;
    repeat (4) @(posedge clk);
    rst_n <= 1;
    @(posedge clk);
    code = $fscanf(fi, "%d", kind);
    while (kind != 0) begin
      if (kind == 1) begin
        code = $fscanf(fi, "%d %d %d", n, relu, gaps);
        cfg_relu <= relu[0];
        for (c = 0; c < N; c = c + 1) begin
          code = $fscanf(fi, "%d %d %d", b, m, s);
          cfg_bias[32*c +: 32] <= b; cfg_mult[16*c +: 16] <= m[15:0]; cfg_shift[6*c +: 6] <= s[5:0];
        end
        for (k = 0; k < n; k = k + 1) begin
          code = $fscanf(fi, "%h %h", ra, rb);
          if (gaps != 0) while (lfsr[0]) begin in_valid <= 0; @(posedge clk); end
          in_valid <= 1; in_a <= ra; in_b <= rb; in_last <= (k == n - 1);
          @(posedge clk);
          while (!in_ready) @(posedge clk);
        end
        in_valid <= 0; in_last <= 0;
        want = want + N; macs = macs + n * N * N;
      end else begin
        code = $fscanf(fi, "%d", n);
        for (k = 0; k < 4 * n; k = k + 1) begin
          code = $fscanf(fi, "%h", ra);
          p_valid <= 1; p_data <= ra;
          @(posedge clk);
        end
        p_valid <= 0;
        want = want + n;
      end
      while (rows < want) @(posedge clk);
      code = $fscanf(fi, "%d", kind);
    end
    $fclose(fo);
    $display("DONE rows=%0d cycles=%0d macs=%0d", rows, cycles, macs);
    $finish;
  end
endmodule
