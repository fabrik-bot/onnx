# Copyright (c) ONNX Project Contributors

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib.util
import sys
import types
import unittest

import numpy as np
from numpy.testing import assert_allclose


def _load_op_common_pool():
    """Load _op_common_pool without requiring the full onnx C extension."""
    # Load _op_common_indices (no onnx dependency)
    spec_indices = importlib.util.spec_from_file_location(
        "onnx.reference.ops._op_common_indices",
        "/workspace/repo/onnx/reference/ops/_op_common_indices.py",
    )
    mod_indices = importlib.util.module_from_spec(spec_indices)
    sys.modules["onnx.reference.ops._op_common_indices"] = mod_indices
    spec_indices.loader.exec_module(mod_indices)

    # Create minimal stub for OpRun
    class OpRun:
        pass

    op_run_mod = types.ModuleType("onnx.reference.op_run")
    op_run_mod.OpRun = OpRun
    sys.modules["onnx.reference.op_run"] = op_run_mod

    # Load _op_common_pool
    spec_pool = importlib.util.spec_from_file_location(
        "onnx.reference.ops._op_common_pool",
        "/workspace/repo/onnx/reference/ops/_op_common_pool.py",
    )
    mod_pool = importlib.util.module_from_spec(spec_pool)
    sys.modules["onnx.reference.ops._op_common_pool"] = mod_pool
    spec_pool.loader.exec_module(mod_pool)
    return mod_pool


_mod = _load_op_common_pool()
_get_output_shape_no_ceil = _mod._get_output_shape_no_ceil
_get_output_shape = _mod._get_output_shape
_get_pad_shape = _mod._get_pad_shape
_pool = _mod._pool


class TestGetOutputShapeNoCeilWithDilations(unittest.TestCase):
    def test_valid_pad_no_dilation_baseline(self):
        # Without dilation: output = ceil((4 - (2-1)) / 1) = 3 (current behavior, no dilation)
        out = _get_output_shape_no_ceil(
            auto_pad="VALID",
            input_spatial_shape=(4,),
            kernel_spatial_shape=(2,),
            strides_spatial=(1,),
        )
        self.assertEqual(out, (3,))

    def test_valid_pad_dilation_2_produces_correct_output_shape(self):
        # With dilation=2, effective kernel = (2-1)*2+1 = 3
        # output = ceil((4 - 3) / 1) = 1... actually for VALID:
        # output = ceil((input - effective_kernel + 1) / stride)
        # Wait, let me re-derive: the formula from ONNX spec (and op_pool_common.py):
        # dim_size = (input + pad - dilation*(kernel-1) - 1) / stride + 1
        # With VALID (pad=0): (4 + 0 - 2*(2-1) - 1) / 1 + 1 = (4 - 2 - 1) / 1 + 1 = 2
        # So expected = 2
        out = _get_output_shape_no_ceil(
            auto_pad="VALID",
            input_spatial_shape=(4,),
            kernel_spatial_shape=(2,),
            strides_spatial=(1,),
            dilations=(2,),
        )
        self.assertEqual(out, (2,))

    def test_valid_pad_dilation_2_2d_produces_correct_output_shape(self):
        # From the lppool_2d_dilations test:
        # input 4x4, kernel 2x2, stride 1, dilation 2 -> output 2x2
        out = _get_output_shape_no_ceil(
            auto_pad="VALID",
            input_spatial_shape=(4, 4),
            kernel_spatial_shape=(2, 2),
            strides_spatial=(1, 1),
            dilations=(2, 2),
        )
        self.assertEqual(out, (2, 2))

    def test_valid_pad_dilation_1_matches_no_dilation_baseline(self):
        # Dilation=1 should produce same result as no dilation
        out = _get_output_shape_no_ceil(
            auto_pad="VALID",
            input_spatial_shape=(4,),
            kernel_spatial_shape=(2,),
            strides_spatial=(1,),
            dilations=(1,),
        )
        self.assertEqual(out, (3,))

    def test_same_upper_unaffected_by_dilation(self):
        # SAME_UPPER doesn't use effective kernel in its output shape formula
        out = _get_output_shape_no_ceil(
            auto_pad="SAME_UPPER",
            input_spatial_shape=(4,),
            kernel_spatial_shape=(2,),
            strides_spatial=(1,),
            dilations=(2,),
        )
        self.assertEqual(out, (4,))


class TestGetOutputShapeWithDilations(unittest.TestCase):
    def test_valid_pad_dilation_2_2d_produces_correct_output_shape(self):
        # input 4x4, kernel 2x2, stride 1, dilation 2 -> output 2x2
        out = _get_output_shape(
            auto_pad="VALID",
            input_spatial_shape=(4, 4),
            kernel_spatial_shape=(2, 2),
            strides_spatial=(1, 1),
            pad_shape=(0, 0),
            ceil_mode=0,
            dilations=(2, 2),
        )
        self.assertEqual(out, (2, 2))

    def test_valid_pad_dilation_2_ceil_mode_produces_correct_output_shape(self):
        # With ceil_mode=1, same input/kernel/dilation should still give 2x2
        out = _get_output_shape(
            auto_pad="VALID",
            input_spatial_shape=(4, 4),
            kernel_spatial_shape=(2, 2),
            strides_spatial=(1, 1),
            pad_shape=(0, 0),
            ceil_mode=1,
            dilations=(2, 2),
        )
        self.assertEqual(out, (2, 2))


class TestGetPadShapeWithDilations(unittest.TestCase):
    def test_same_upper_dilation_2_pad_shape(self):
        # With SAME_UPPER, dilation=2, input=4, kernel=2, stride=1:
        # out_shape = 4 (SAME)
        # pad = (out-1)*stride + effective_kernel - input
        #      = (4-1)*1 + ((2-1)*2+1) - 4
        #      = 3 + 3 - 4 = 2
        out_shape = (4,)
        pad = _get_pad_shape(
            auto_pad="SAME_UPPER",
            input_spatial_shape=(4,),
            kernel_spatial_shape=(2,),
            strides_spatial=(1,),
            output_spatial_shape=out_shape,
            dilations=(2,),
        )
        self.assertEqual(pad, (2,))

    def test_same_upper_no_dilation_pad_shape(self):
        # Without dilation (or dilation=1): effective_kernel = kernel
        # pad = (4-1)*1 + 2 - 4 = 1
        out_shape = (4,)
        pad = _get_pad_shape(
            auto_pad="SAME_UPPER",
            input_spatial_shape=(4,),
            kernel_spatial_shape=(2,),
            strides_spatial=(1,),
            output_spatial_shape=out_shape,
            dilations=(1,),
        )
        self.assertEqual(pad, (1,))


class TestPoolWithDilations(unittest.TestCase):
    def test_pool_avg_dilation_2_2d_output_shape(self):
        # input 4x4, kernel 2x2, stride 1, dilation 2 -> output 2x2
        x = np.array(
            [
                [
                    [
                        [1.0, 2.0, 3.0, 4.0],
                        [5.0, 6.0, 7.0, 8.0],
                        [9.0, 10.0, 11.0, 12.0],
                        [13.0, 14.0, 15.0, 16.0],
                    ]
                ]
            ],
            dtype=np.float32,
        )
        x_shape = x.shape
        kernel_shape = (2, 2)
        strides_shape = (1, 1)
        dilations = (2, 2)
        out_shape = (2, 2)
        pad_shape = (0, 0)

        result = _pool(
            padded=x,
            x_shape=x_shape,
            kernel_shape=kernel_shape,
            strides_shape=strides_shape,
            out_shape=out_shape,
            pad_shape=pad_shape,
            pooling_type="AVG",
            count_include_pad=0,
            ceil_mode=0,
            indices=False,
            dilations=dilations,
        )
        # Result must be exactly shape (1, 1, 2, 2)
        self.assertEqual(result.shape, (1, 1, 2, 2))

    def test_pool_avg_dilation_2_2d_correct_values(self):
        # With dilation=2, kernel=2x2, stride=1:
        # Window for output[0,0] samples: (0,0),(0,2),(2,0),(2,2) -> avg of 1,3,9,11 = 6
        # Window for output[0,1] samples: (0,1),(0,3),(2,1),(2,3) -> avg of 2,4,10,12 = 7
        # Window for output[1,0] samples: (1,0),(1,2),(3,0),(3,2) -> avg of 5,7,13,15 = 10
        # Window for output[1,1] samples: (1,1),(1,3),(3,1),(3,3) -> avg of 6,8,14,16 = 11
        x = np.array(
            [
                [
                    [
                        [1.0, 2.0, 3.0, 4.0],
                        [5.0, 6.0, 7.0, 8.0],
                        [9.0, 10.0, 11.0, 12.0],
                        [13.0, 14.0, 15.0, 16.0],
                    ]
                ]
            ],
            dtype=np.float32,
        )
        x_shape = x.shape
        kernel_shape = (2, 2)
        strides_shape = (1, 1)
        dilations = (2, 2)
        out_shape = (2, 2)
        pad_shape = (0, 0)

        result = _pool(
            padded=x,
            x_shape=x_shape,
            kernel_shape=kernel_shape,
            strides_shape=strides_shape,
            out_shape=out_shape,
            pad_shape=pad_shape,
            pooling_type="AVG",
            count_include_pad=0,
            ceil_mode=0,
            indices=False,
            dilations=dilations,
        )
        expected = np.array([[[[6.0, 7.0], [10.0, 11.0]]]], dtype=np.float32)
        assert_allclose(result, expected)

    def test_pool_max_dilation_2_2d_correct_values(self):
        # With dilation=2, kernel=2x2, stride=1:
        # Window for output[0,0] samples: (0,0),(0,2),(2,0),(2,2) -> max of 1,3,9,11 = 11
        # Window for output[0,1] samples: (0,1),(0,3),(2,1),(2,3) -> max of 2,4,10,12 = 12
        # Window for output[1,0] samples: (1,0),(1,2),(3,0),(3,2) -> max of 5,7,13,15 = 15
        # Window for output[1,1] samples: (1,1),(1,3),(3,1),(3,3) -> max of 6,8,14,16 = 16
        x = np.array(
            [
                [
                    [
                        [1.0, 2.0, 3.0, 4.0],
                        [5.0, 6.0, 7.0, 8.0],
                        [9.0, 10.0, 11.0, 12.0],
                        [13.0, 14.0, 15.0, 16.0],
                    ]
                ]
            ],
            dtype=np.float32,
        )
        x_shape = x.shape
        kernel_shape = (2, 2)
        strides_shape = (1, 1)
        dilations = (2, 2)
        out_shape = (2, 2)
        pad_shape = (0, 0)

        result = _pool(
            padded=x,
            x_shape=x_shape,
            kernel_shape=kernel_shape,
            strides_shape=strides_shape,
            out_shape=out_shape,
            pad_shape=pad_shape,
            pooling_type="MAX",
            count_include_pad=0,
            ceil_mode=0,
            indices=False,
            dilations=dilations,
        )
        expected = np.array([[[[11.0, 12.0], [15.0, 16.0]]]], dtype=np.float32)
        assert_allclose(result, expected)

    def test_pool_dilation_1_unchanged_behavior(self):
        # Dilation=1 should behave identically to no-dilation (baseline regression check)
        x = np.array(
            [[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]]],
            dtype=np.float32,
        )
        x_shape = x.shape
        kernel_shape = (2, 2)
        strides_shape = (1, 1)
        out_shape = (2, 2)
        pad_shape = (0, 0)

        result_with_dilation_1 = _pool(
            padded=x,
            x_shape=x_shape,
            kernel_shape=kernel_shape,
            strides_shape=strides_shape,
            out_shape=out_shape,
            pad_shape=pad_shape,
            pooling_type="AVG",
            count_include_pad=0,
            ceil_mode=0,
            indices=False,
            dilations=(1, 1),
        )
        result_no_dilation = _pool(
            padded=x,
            x_shape=x_shape,
            kernel_shape=kernel_shape,
            strides_shape=strides_shape,
            out_shape=out_shape,
            pad_shape=pad_shape,
            pooling_type="AVG",
            count_include_pad=0,
            ceil_mode=0,
            indices=False,
        )
        assert_allclose(result_with_dilation_1, result_no_dilation)


if __name__ == "__main__":
    unittest.main()
