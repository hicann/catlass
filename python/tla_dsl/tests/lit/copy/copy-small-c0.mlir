// RUN: %tla_compile %s -o - | %filecheck %s
// RUN: sed 's/f32/ui32/g' %s | %tla_compile - -o - | %filecheck %s --check-prefix=UINT

// Padded GM pitch, compact L1 and full L0 fractals all have different strides.
!origin = !tla.shape<17,3>
!transposed = !tla.shape<3,17>
!zero = !tla.coord<0,0>
!gm = !tla.ptr<f32, gm, 4>
!l1 = !tla.ptr<f32, l1, 32>
!a = !tla.ptr<f32, l0a, 512>
!b = !tla.ptr<f32, l0b, 512>
!rows = !tla.tensor<!tla.layout<!origin, !tla.stride<6,1>, !origin, RowMajor>, !zero, !gm>
!cols = !tla.tensor<!tla.layout<!transposed, !tla.stride<1,3>, !transposed, ColumnMajor>, !zero, !gm>
!packedRows = !tla.tensor<!tla.layout<!tla.shape<17,4>, !tla.stride<4,1>, !origin, zNSmallC0>, !zero, !l1>
!packedCols = !tla.tensor<!tla.layout<!tla.shape<4,17>, !tla.stride<1,4>, !transposed, nZSmallC0>, !zero, !l1>
!rowA = !tla.tensor<!tla.layout<!tla.shape<(16,2),(8,1)>, !tla.stride<(8,128),(1,256)>, !origin, zN>, !zero, !a>
!colA = !tla.tensor<!tla.layout<!tla.shape<(16,1),(8,3)>, !tla.stride<(8,128),(1,128)>, !transposed, zN>, !zero, !a>
!rowB = !tla.tensor<!tla.layout<!tla.shape<(8,3),(16,1)>, !tla.stride<(1,128),(8,128)>, !origin, nZ>, !zero, !b>

module {
  tla.func @small_c0(%r: !rows, %c: !cols) {
    %base = tla.alloc_ptr{size_bytes = 320} -> !l1
    %view = tla.make_tensor_like %base like %r layoutTag(<zNSmallC0>) : !l1, !rows -> !packedRows
    %alias = tla.tensor_ptr %view : !packedRows -> !l1
    %offset = arith.constant 8 : index
    %rp = tla.ptr_add %alias, %offset : !l1, index -> !l1
    %cp = tla.alloc_ptr{size_bytes = 288} -> !l1
    %ap = tla.alloc_ptr{size_bytes = 1024} -> !a
    %tp = tla.alloc_ptr{size_bytes = 1536} -> !a
    %addr = arith.constant 64000 : i64
    %bp = tla.inttoptr %addr : i64 -> !b
    %x = tla.make_tensor_like %rp like %r layoutTag(<zNSmallC0>) : !l1, !rows -> !packedRows
    %y = tla.make_tensor_like %cp like %c layoutTag(<nZSmallC0>) : !l1, !cols -> !packedCols
    %a = tla.make_tensor_like %ap like %x layoutTag(<zN>) : !a, !packedRows -> !rowA
    %t = tla.make_tensor_like %tp like %y layoutTag(<zN>) : !a, !packedCols -> !colA
    %b = tla.make_tensor_like %bp like %x layoutTag(<nZ>) : !b, !packedRows -> !rowB
    tla.cube {
      tla.copy %x, %r : !packedRows, !rows
      tla.copy %y, %c : !packedCols, !cols
      tla.copy %a, %x : !rowA, !packedRows
      tla.copy %t, %y : !colA, !packedCols
      tla.copy %b, %x : !rowB, !packedRows
    }
    tla.return
  }
}

// CHECK-DAG: func.func private @copy_gm_RowMajor_to_l1_zNSmallC0_float{{.*}}llvm.emit_c_interface
// CHECK-DAG: func.func private @copy_l1_zNSmallC0_to_l0b_nZ_float{{.*}}#hivm.func_core_type<AIC>
// CHECK: call @copy_gm_RowMajor_to_l1_zNSmallC0_float
// CHECK: call @copy_gm_ColumnMajor_to_l1_nZSmallC0_float
// CHECK: call @copy_l1_zNSmallC0_to_l0a_zN_float
// CHECK: call @copy_l1_nZSmallC0_to_l0a_zN_float
// CHECK: call @copy_l1_zNSmallC0_to_l0b_nZ_float
// UINT: call @copy_gm_ColumnMajor_to_l1_nZSmallC0_uint32_t
// UINT: call @copy_l1_nZSmallC0_to_l0a_zN_uint32_t
