# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pytest

import catlass.tla as tla
from end_to_end.complex_register_transfer import complex_transfer_kernel


def _tile(dtype, extent):
    return tla.make_fake_tensor(dtype, (extent,), (1,), layout_tag=tla.arch.RowMajor)


@pytest.mark.parametrize(
    "dtype,wide,dist,mode,op_name",
    [
        (tla.ComplexFloat16, False, "brc_b32", "aligned", "tla.load "),
        (tla.ComplexFloat16, False, "e2b_b32", "aligned", "tla.load "),
        (tla.ComplexFloat16, False, "unpack_b32", "aligned", "tla.load "),
        (tla.ComplexFloat32, False, "blk", "aligned", "tla.load "),
        (tla.ComplexFloat16, False, "norm", "update", "tla.load_update "),
        (tla.ComplexFloat32, False, "norm", "unaligned_update", "tla.load_unalign_update "),
        (tla.ComplexFloat16, True, "norm", "unaligned", "tla.load_x2 "),
        (tla.ComplexFloat32, True, "norm", "update", "tla.store_update "),
        (tla.ComplexFloat32, True, "norm", "unaligned_update", "tla.load_update "),
    ],
)
def test_complex_register_transfer(dtype, wide, dist, mode, op_name):
    length = tla.arch.VLx2 if wide else None
    size = (4096 if wide else 2048) // dtype.width
    span = (3 if mode == "unaligned_update" else 2) * size
    src = _tile(dtype, span)
    dst = _tile(dtype, span if mode != "aligned" else size)
    ir = complex_transfer_kernel.dump_mlir(type_args=(src, dst, length, dist, mode))
    assert op_name in ir
    if dist != "norm":
        assert f"#tla.load_dist<{dist}>" in ir
