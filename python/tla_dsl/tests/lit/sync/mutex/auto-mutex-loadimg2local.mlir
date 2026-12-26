// RUN: %tla_compile %s -o - --mlir-print-ir-after=tla-insert-auto-mutex > %t 2>&1
// RUN: %filecheck %s --check-prefix=CHECK < %t
//
// tla.loadimg2local takes part in auto-mutex like the fill whose tile it produces:
// the bc helper ends in an MTE2 copy that writes the L1 destination, so that tile is
// locked with the <mte2> pipe for the duration of the load. The GM image it reads is a
// kernel argument, not a tile, so the destination is the op's only resource.

module {
  tla.func @aipp_load(%arg0: !tla.tensor<!tla.layout<!tla.shape<16,16>, !tla.stride<16,1>, !tla.shape<16,16>, RowMajor>, !tla.coord<0,0>, !tla.ptr<ui8, gm, 1>>)  attributes {tla.auto_sync = "v0"} {
    %0 = tla.alloc_ptr{size_bytes = 1408} -> !tla.ptr<i8, l1, 32>
    %1 = tla.make_shape -> !tla.shape<1408>
    %2 = tla.make_stride -> !tla.stride<1>
    %3 = tla.make_layout %1, %2 {layoutTag = #tla.layout_tag<VectorLayout>} : !tla.shape<1408>, !tla.stride<1> -> !tla.layout<!tla.shape<1408>, !tla.stride<1>, !tla.shape<1408>, VectorLayout>
    %4 = tla.make_coord -> !tla.coord<0>
    %5 = tla.make_tensor %0, %3, %4 : !tla.ptr<i8, l1, 32>, !tla.layout<!tla.shape<1408>, !tla.stride<1>, !tla.shape<1408>, VectorLayout>, !tla.coord<0> -> !tla.tensor<!tla.layout<!tla.shape<1408>, !tla.stride<1>, !tla.shape<1408>, VectorLayout>, !tla.coord<0>, !tla.ptr<i8, l1, 32>>
    tla.cube {
      %c16 = arith.constant 16 : index
      %c2 = arith.constant 2 : index
      %c0 = arith.constant 0 : index
      %c8 = arith.constant 8 : index
      %c4 = arith.constant 4 : index
      %c0_0 = arith.constant 0 : index
      %c0_1 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2_2 = arith.constant 2 : index
      %c9 = arith.constant 9 : index
      %c0_3 = arith.constant 0 : index
      %c0_4 = arith.constant 0 : index
      %c0_5 = arith.constant 0 : index
      %c0_6 = arith.constant 0 : index
      %c0_7 = arith.constant 0 : index
      %c0_8 = arith.constant 0 : index
      %c0_9 = arith.constant 0 : index
      %c0_10 = arith.constant 0 : index
      %c0_11 = arith.constant 0 : index
      %c0_12 = arith.constant 0 : index
      %c0_13 = arith.constant 0 : index
      %c0_14 = arith.constant 0 : index
      %c0_15 = arith.constant 0 : index
      %c0_16 = arith.constant 0 : index
      %c0_17 = arith.constant 0 : index
      %c0_18 = arith.constant 0 : index
      %c0_19 = arith.constant 0 : index
      %c0_20 = arith.constant 0 : index
      %c0_21 = arith.constant 0 : index
      %c0_22 = arith.constant 0 : index
      %c0_23 = arith.constant 0 : index
      %c0_24 = arith.constant 0 : index
      %c0_25 = arith.constant 0 : index
      %c0_26 = arith.constant 0 : index
      %c0_27 = arith.constant 0 : index
      %c0_28 = arith.constant 0 : index
      %c0_29 = arith.constant 0 : index
      %c0_30 = arith.constant 0 : index
      %c0_31 = arith.constant 0 : index
      %c0_32 = arith.constant 0 : index
      %c0_33 = arith.constant 0 : index
      %c0_34 = arith.constant 0 : index
      %c0_35 = arith.constant 0 : index
      %c15360 = arith.constant 15360 : index
      %c15360_36 = arith.constant 15360 : index
      %c15360_37 = arith.constant 15360 : index
      tla.loadimg2local %5, %arg0 window(%c16, %c2, %c0, %c8, %c4, %c0_0, %c0_1, %c1, %c2_2) format(%c9) padding(%c0_3, %c0_29, %c0_30, %c0_31, %c0_32) swap(%c0_4, %c0_5, %c0_6) channel_padding(%c0_7, %c0_28) dtc(%c0_9, %c0_10, %c0_11, %c0_33, %c0_34, %c0_35, %c15360, %c15360_36, %c15360_37) csc(%c0_12, %c0_13, %c0_14, %c0_15, %c0_16, %c0_17, %c0_18, %c0_19, %c0_20, %c0_21, %c0_22, %c0_23, %c0_24, %c0_25, %c0_26, %c0_27) single_line(%c0_8) : !tla.tensor<!tla.layout<!tla.shape<1408>, !tla.stride<1>, !tla.shape<1408>, VectorLayout>, !tla.coord<0>, !tla.ptr<i8, l1, 32>>, !tla.tensor<!tla.layout<!tla.shape<16,16>, !tla.stride<16,1>, !tla.shape<16,16>, RowMajor>, !tla.coord<0,0>, !tla.ptr<ui8, gm, 1>>
    }
    tla.return
  }
}

// CHECK-LABEL: func.func @aipp_load
// CHECK-NOT: tla.auto_sync
// CHECK: %[[L1:.*]] = tla.mutex "auto_l1_0_1408" {id = 0 : i64} -> !tla.mutex
// CHECK: tla.mutex_lock %[[L1]][<mte2>] : !tla.mutex
// CHECK-NEXT: tla.loadimg2local
// CHECK-NEXT: tla.mutex_unlock %[[L1]][<mte2>] : !tla.mutex
