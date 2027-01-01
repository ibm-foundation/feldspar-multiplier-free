`timescale 1ns/1ps
module sky130_fd_sc_hd__a211o_1 (output X, input A1, input A2, input B1, input C1);
  assign X = (A1&A2) | (B1) | (C1);
  specify
    (A1 => X) = (1.0,1.0);
    (A2 => X) = (1.0,1.0);
    (B1 => X) = (1.0,1.0);
    (C1 => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__a211oi_1 (output Y, input A1, input A2, input B1, input C1);
  assign Y = (~A1&~B1&~C1) | (~A2&~B1&~C1);
  specify
    (A1 => Y) = (1.0,1.0);
    (A2 => Y) = (1.0,1.0);
    (B1 => Y) = (1.0,1.0);
    (C1 => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__a21bo_1 (output X, input A1, input A2, input B1_N);
  assign X = (A1&A2) | (~B1_N);
  specify
    (A1 => X) = (1.0,1.0);
    (A2 => X) = (1.0,1.0);
    (B1_N => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__a21boi_0 (output Y, input A1, input A2, input B1_N);
  assign Y = (~A1&B1_N) | (~A2&B1_N);
  specify
    (A1 => Y) = (1.0,1.0);
    (A2 => Y) = (1.0,1.0);
    (B1_N => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__a21o_1 (output X, input A1, input A2, input B1);
  assign X = (A1&A2) | (B1);
  specify
    (A1 => X) = (1.0,1.0);
    (A2 => X) = (1.0,1.0);
    (B1 => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__a21oi_1 (output Y, input A1, input A2, input B1);
  assign Y = (~A1&~B1) | (~A2&~B1);
  specify
    (A1 => Y) = (1.0,1.0);
    (A2 => Y) = (1.0,1.0);
    (B1 => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__a221o_1 (output X, input A1, input A2, input B1, input B2, input C1);
  assign X = (B1&B2) | (A1&A2) | (C1);
  specify
    (A1 => X) = (1.0,1.0);
    (A2 => X) = (1.0,1.0);
    (B1 => X) = (1.0,1.0);
    (B2 => X) = (1.0,1.0);
    (C1 => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__a22o_1 (output X, input A1, input A2, input B1, input B2);
  assign X = (B1&B2) | (A1&A2);
  specify
    (A1 => X) = (1.0,1.0);
    (A2 => X) = (1.0,1.0);
    (B1 => X) = (1.0,1.0);
    (B2 => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__a22oi_1 (output Y, input A1, input A2, input B1, input B2);
  assign Y = (~A1&~B1) | (~A1&~B2) | (~A2&~B1) | (~A2&~B2);
  specify
    (A1 => Y) = (1.0,1.0);
    (A2 => Y) = (1.0,1.0);
    (B1 => Y) = (1.0,1.0);
    (B2 => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__a2bb2oi_1 (output Y, input A1_N, input A2_N, input B1, input B2);
  assign Y = (A1_N&~B1) | (A1_N&~B2) | (A2_N&~B1) | (A2_N&~B2);
  specify
    (A1_N => Y) = (1.0,1.0);
    (A2_N => Y) = (1.0,1.0);
    (B1 => Y) = (1.0,1.0);
    (B2 => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__a311o_1 (output X, input A1, input A2, input A3, input B1, input C1);
  assign X = (A1&A2&A3) | (B1) | (C1);
  specify
    (A1 => X) = (1.0,1.0);
    (A2 => X) = (1.0,1.0);
    (A3 => X) = (1.0,1.0);
    (B1 => X) = (1.0,1.0);
    (C1 => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__a311oi_1 (output Y, input A1, input A2, input A3, input B1, input C1);
  assign Y = (~A1&~B1&~C1) | (~A2&~B1&~C1) | (~A3&~B1&~C1);
  specify
    (A1 => Y) = (1.0,1.0);
    (A2 => Y) = (1.0,1.0);
    (A3 => Y) = (1.0,1.0);
    (B1 => Y) = (1.0,1.0);
    (C1 => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__a31o_1 (output X, input A1, input A2, input A3, input B1);
  assign X = (A1&A2&A3) | (B1);
  specify
    (A1 => X) = (1.0,1.0);
    (A2 => X) = (1.0,1.0);
    (A3 => X) = (1.0,1.0);
    (B1 => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__a31oi_1 (output Y, input A1, input A2, input A3, input B1);
  assign Y = (~A1&~B1) | (~A2&~B1) | (~A3&~B1);
  specify
    (A1 => Y) = (1.0,1.0);
    (A2 => Y) = (1.0,1.0);
    (A3 => Y) = (1.0,1.0);
    (B1 => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__a32o_1 (output X, input A1, input A2, input A3, input B1, input B2);
  assign X = (A1&A2&A3) | (B1&B2);
  specify
    (A1 => X) = (1.0,1.0);
    (A2 => X) = (1.0,1.0);
    (A3 => X) = (1.0,1.0);
    (B1 => X) = (1.0,1.0);
    (B2 => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__a32oi_1 (output Y, input A1, input A2, input A3, input B1, input B2);
  assign Y = (~A1&~B1) | (~A1&~B2) | (~A2&~B1) | (~A3&~B1) | (~A2&~B2) | (~A3&~B2);
  specify
    (A1 => Y) = (1.0,1.0);
    (A2 => Y) = (1.0,1.0);
    (A3 => Y) = (1.0,1.0);
    (B1 => Y) = (1.0,1.0);
    (B2 => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__and2_0 (output X, input A, input B);
  assign X = (A&B);
  specify
    (A => X) = (1.0,1.0);
    (B => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__and3_1 (output X, input A, input B, input C);
  assign X = (A&B&C);
  specify
    (A => X) = (1.0,1.0);
    (B => X) = (1.0,1.0);
    (C => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__and3b_1 (output X, input A_N, input B, input C);
  assign X = (~A_N&B&C);
  specify
    (A_N => X) = (1.0,1.0);
    (B => X) = (1.0,1.0);
    (C => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__and4_1 (output X, input A, input B, input C, input D);
  assign X = (A&B&C&D);
  specify
    (A => X) = (1.0,1.0);
    (B => X) = (1.0,1.0);
    (C => X) = (1.0,1.0);
    (D => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__and4b_1 (output X, input A_N, input B, input C, input D);
  assign X = (~A_N&B&C&D);
  specify
    (A_N => X) = (1.0,1.0);
    (B => X) = (1.0,1.0);
    (C => X) = (1.0,1.0);
    (D => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__clkinv_1 (output Y, input A);
  assign Y = (~A);
  specify
    (A => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__dfxtp_1 (output Q, input CLK, input D);
  reg IQ=0;
  always @(posedge CLK) IQ <= D;
  assign Q = IQ;
  specify
    (posedge CLK => (Q : 1'b0)) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__lpflow_inputiso1p_1 (output X, input A, input SLEEP);
  assign X = (A) | (SLEEP);
  specify
    (A => X) = (1.0,1.0);
    (SLEEP => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__lpflow_isobufsrc_1 (output X, input A, input SLEEP);
  assign X = (A&~SLEEP);
  specify
    (A => X) = (1.0,1.0);
    (SLEEP => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__maj3_1 (output X, input A, input B, input C);
  assign X = (A&B) | (A&C) | (B&C);
  specify
    (A => X) = (1.0,1.0);
    (B => X) = (1.0,1.0);
    (C => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__mux2_1 (output X, input A0, input A1, input S);
  assign X = (A0&~S) | (A1&S);
  specify
    (A0 => X) = (1.0,1.0);
    (A1 => X) = (1.0,1.0);
    (S => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__mux2i_1 (output Y, input A0, input A1, input S);
  assign Y = (~A0&~S) | (~A1&S);
  specify
    (A0 => Y) = (1.0,1.0);
    (A1 => Y) = (1.0,1.0);
    (S => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__mux4_2 (output X, input A0, input A1, input A2, input A3, input S0, input S1);
  assign X = (A0&~S0&~S1) | (A1&S0&~S1) | (A2&~S0&S1) | (A3&S0&S1);
  specify
    (A0 => X) = (1.0,1.0);
    (A1 => X) = (1.0,1.0);
    (A2 => X) = (1.0,1.0);
    (A3 => X) = (1.0,1.0);
    (S0 => X) = (1.0,1.0);
    (S1 => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__nand2_1 (output Y, input A, input B);
  assign Y = (~A) | (~B);
  specify
    (A => Y) = (1.0,1.0);
    (B => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__nand2b_1 (output Y, input A_N, input B);
  assign Y = (A_N) | (~B);
  specify
    (A_N => Y) = (1.0,1.0);
    (B => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__nand3_1 (output Y, input A, input B, input C);
  assign Y = (~A) | (~B) | (~C);
  specify
    (A => Y) = (1.0,1.0);
    (B => Y) = (1.0,1.0);
    (C => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__nand3b_1 (output Y, input A_N, input B, input C);
  assign Y = (A_N) | (~B) | (~C);
  specify
    (A_N => Y) = (1.0,1.0);
    (B => Y) = (1.0,1.0);
    (C => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__nand4_1 (output Y, input A, input B, input C, input D);
  assign Y = (~A) | (~B) | (~C) | (~D);
  specify
    (A => Y) = (1.0,1.0);
    (B => Y) = (1.0,1.0);
    (C => Y) = (1.0,1.0);
    (D => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__nand4b_1 (output Y, input A_N, input B, input C, input D);
  assign Y = (A_N) | (~B) | (~C) | (~D);
  specify
    (A_N => Y) = (1.0,1.0);
    (B => Y) = (1.0,1.0);
    (C => Y) = (1.0,1.0);
    (D => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__nor2_1 (output Y, input A, input B);
  assign Y = (~A&~B);
  specify
    (A => Y) = (1.0,1.0);
    (B => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__nor2b_1 (output Y, input A, input B_N);
  assign Y = (~A&B_N);
  specify
    (A => Y) = (1.0,1.0);
    (B_N => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__nor3_1 (output Y, input A, input B, input C);
  assign Y = (~A&~B&~C);
  specify
    (A => Y) = (1.0,1.0);
    (B => Y) = (1.0,1.0);
    (C => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__nor3b_1 (output Y, input A, input B, input C_N);
  assign Y = (~A&~B&C_N);
  specify
    (A => Y) = (1.0,1.0);
    (B => Y) = (1.0,1.0);
    (C_N => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__nor4_1 (output Y, input A, input B, input C, input D);
  assign Y = (~A&~B&~C&~D);
  specify
    (A => Y) = (1.0,1.0);
    (B => Y) = (1.0,1.0);
    (C => Y) = (1.0,1.0);
    (D => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__nor4b_1 (output Y, input A, input B, input C, input D_N);
  assign Y = (~A&~B&~C&D_N);
  specify
    (A => Y) = (1.0,1.0);
    (B => Y) = (1.0,1.0);
    (C => Y) = (1.0,1.0);
    (D_N => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__o211ai_1 (output Y, input A1, input A2, input B1, input C1);
  assign Y = (~A1&~A2) | (~B1) | (~C1);
  specify
    (A1 => Y) = (1.0,1.0);
    (A2 => Y) = (1.0,1.0);
    (B1 => Y) = (1.0,1.0);
    (C1 => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__o21a_1 (output X, input A1, input A2, input B1);
  assign X = (A1&B1) | (A2&B1);
  specify
    (A1 => X) = (1.0,1.0);
    (A2 => X) = (1.0,1.0);
    (B1 => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__o21ai_0 (output Y, input A1, input A2, input B1);
  assign Y = (~A1&~A2) | (~B1);
  specify
    (A1 => Y) = (1.0,1.0);
    (A2 => Y) = (1.0,1.0);
    (B1 => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__o21ba_1 (output X, input A1, input A2, input B1_N);
  assign X = (A1&~B1_N) | (A2&~B1_N);
  specify
    (A1 => X) = (1.0,1.0);
    (A2 => X) = (1.0,1.0);
    (B1_N => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__o21bai_1 (output Y, input A1, input A2, input B1_N);
  assign Y = (~A1&~A2) | (B1_N);
  specify
    (A1 => Y) = (1.0,1.0);
    (A2 => Y) = (1.0,1.0);
    (B1_N => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__o221ai_1 (output Y, input A1, input A2, input B1, input B2, input C1);
  assign Y = (~B1&~B2) | (~A1&~A2) | (~C1);
  specify
    (A1 => Y) = (1.0,1.0);
    (A2 => Y) = (1.0,1.0);
    (B1 => Y) = (1.0,1.0);
    (B2 => Y) = (1.0,1.0);
    (C1 => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__o22a_1 (output X, input A1, input A2, input B1, input B2);
  assign X = (A1&B1) | (A2&B1) | (A1&B2) | (A2&B2);
  specify
    (A1 => X) = (1.0,1.0);
    (A2 => X) = (1.0,1.0);
    (B1 => X) = (1.0,1.0);
    (B2 => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__o22ai_1 (output Y, input A1, input A2, input B1, input B2);
  assign Y = (~B1&~B2) | (~A1&~A2);
  specify
    (A1 => Y) = (1.0,1.0);
    (A2 => Y) = (1.0,1.0);
    (B1 => Y) = (1.0,1.0);
    (B2 => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__o2bb2ai_1 (output Y, input A1_N, input A2_N, input B1, input B2);
  assign Y = (~B1&~B2) | (A1_N&A2_N);
  specify
    (A1_N => Y) = (1.0,1.0);
    (A2_N => Y) = (1.0,1.0);
    (B1 => Y) = (1.0,1.0);
    (B2 => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__o311a_1 (output X, input A1, input A2, input A3, input B1, input C1);
  assign X = (A1&B1&C1) | (A2&B1&C1) | (A3&B1&C1);
  specify
    (A1 => X) = (1.0,1.0);
    (A2 => X) = (1.0,1.0);
    (A3 => X) = (1.0,1.0);
    (B1 => X) = (1.0,1.0);
    (C1 => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__o311ai_0 (output Y, input A1, input A2, input A3, input B1, input C1);
  assign Y = (~A1&~A2&~A3) | (~B1) | (~C1);
  specify
    (A1 => Y) = (1.0,1.0);
    (A2 => Y) = (1.0,1.0);
    (A3 => Y) = (1.0,1.0);
    (B1 => Y) = (1.0,1.0);
    (C1 => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__o31a_1 (output X, input A1, input A2, input A3, input B1);
  assign X = (A1&B1) | (A2&B1) | (A3&B1);
  specify
    (A1 => X) = (1.0,1.0);
    (A2 => X) = (1.0,1.0);
    (A3 => X) = (1.0,1.0);
    (B1 => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__o31ai_1 (output Y, input A1, input A2, input A3, input B1);
  assign Y = (~A1&~A2&~A3) | (~B1);
  specify
    (A1 => Y) = (1.0,1.0);
    (A2 => Y) = (1.0,1.0);
    (A3 => Y) = (1.0,1.0);
    (B1 => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__o32ai_1 (output Y, input A1, input A2, input A3, input B1, input B2);
  assign Y = (~A1&~A2&~A3) | (~B1&~B2);
  specify
    (A1 => Y) = (1.0,1.0);
    (A2 => Y) = (1.0,1.0);
    (A3 => Y) = (1.0,1.0);
    (B1 => Y) = (1.0,1.0);
    (B2 => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__o41ai_1 (output Y, input A1, input A2, input A3, input A4, input B1);
  assign Y = (~A1&~A2&~A3&~A4) | (~B1);
  specify
    (A1 => Y) = (1.0,1.0);
    (A2 => Y) = (1.0,1.0);
    (A3 => Y) = (1.0,1.0);
    (A4 => Y) = (1.0,1.0);
    (B1 => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__or3_1 (output X, input A, input B, input C);
  assign X = (A) | (B) | (C);
  specify
    (A => X) = (1.0,1.0);
    (B => X) = (1.0,1.0);
    (C => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__or3b_1 (output X, input A, input B, input C_N);
  assign X = (A) | (B) | (~C_N);
  specify
    (A => X) = (1.0,1.0);
    (B => X) = (1.0,1.0);
    (C_N => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__or4_1 (output X, input A, input B, input C, input D);
  assign X = (A) | (B) | (C) | (D);
  specify
    (A => X) = (1.0,1.0);
    (B => X) = (1.0,1.0);
    (C => X) = (1.0,1.0);
    (D => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__xnor2_1 (output Y, input A, input B);
  assign Y = (~A&~B) | (A&B);
  specify
    (A => Y) = (1.0,1.0);
    (B => Y) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__xnor3_1 (output X, input A, input B, input C);
  assign X = (~A&~B&~C) | (A&B&~C) | (A&~B&C) | (~A&B&C);
  specify
    (A => X) = (1.0,1.0);
    (B => X) = (1.0,1.0);
    (C => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__xor2_1 (output X, input A, input B);
  assign X = (A&~B) | (~A&B);
  specify
    (A => X) = (1.0,1.0);
    (B => X) = (1.0,1.0);
  endspecify
endmodule

module sky130_fd_sc_hd__xor3_1 (output X, input A, input B, input C);
  assign X = (A&~B&~C) | (~A&B&~C) | (~A&~B&C) | (A&B&C);
  specify
    (A => X) = (1.0,1.0);
    (B => X) = (1.0,1.0);
    (C => X) = (1.0,1.0);
  endspecify
endmodule
