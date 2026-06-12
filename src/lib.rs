//! arrow-compute-typed — workaround-D shape compute kernels.
//!
//! The Rust side wraps Python-side values into arrow-rs arrays, hands
//! them to the canonical kernels, and serializes results back across
//! the WIT boundary. Same trade-off as arrow-ipc-typed: lose
//! zero-copy, gain compose-anywhere.

use std::sync::Arc;

use arrow_arith::aggregate::{sum, min, max};
use arrow_arith::bitwise::{bitwise_and, bitwise_not, bitwise_or, bitwise_xor};
use arrow_arith::boolean::{and_kleene, not as bool_not, or_kleene};
use arrow_arith::numeric::{add, sub, mul, div};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray, UInt64Array,
};
use arrow_cast::cast;
use arrow_ord::cmp::{eq, gt, gt_eq, lt, lt_eq, neq};
use arrow_schema::DataType;
use arrow_select::{filter::filter, take::take};

wit_bindgen::generate!({
    world: "arrow-compute-typed-component",
    path: "wit",
});

use crate::exports::arrow::compute_typed::compute as wit;

struct ArrowComputeTyped;
export!(ArrowComputeTyped);

// ── Conversions: WIT list<option<T>> ↔ arrow-rs typed arrays ───────

fn to_int64_array(values: Vec<Option<i64>>) -> Int64Array {
    Int64Array::from(values)
}

fn to_float64_array(values: Vec<Option<f64>>) -> Float64Array {
    Float64Array::from(values)
}

fn from_int64_array(arr: &dyn Array) -> Vec<Option<i64>> {
    let a = arr.as_any().downcast_ref::<Int64Array>().expect("int64");
    (0..a.len())
        .map(|i| if a.is_null(i) { None } else { Some(a.value(i)) })
        .collect()
}

fn from_float64_array(arr: &dyn Array) -> Vec<Option<f64>> {
    let a = arr.as_any().downcast_ref::<Float64Array>().expect("float64");
    (0..a.len())
        .map(|i| if a.is_null(i) { None } else { Some(a.value(i)) })
        .collect()
}

fn from_bool_array(arr: &BooleanArray) -> Vec<Option<bool>> {
    (0..arr.len())
        .map(|i| if arr.is_null(i) { None } else { Some(arr.value(i)) })
        .collect()
}

fn from_string_array(arr: &dyn Array) -> Vec<Option<String>> {
    let a = arr.as_any().downcast_ref::<StringArray>().expect("utf8");
    (0..a.len())
        .map(|i| if a.is_null(i) { None } else { Some(a.value(i).to_string()) })
        .collect()
}

fn to_bool_array(values: Vec<Option<bool>>) -> BooleanArray {
    BooleanArray::from(values)
}

fn to_string_array(values: Vec<Option<String>>) -> StringArray {
    StringArray::from(values)
}

fn boolean_from(values: Vec<Option<bool>>) -> BooleanArray {
    to_bool_array(values)
}

fn vec_to_int64_indices(values: Vec<Option<i64>>) -> UInt64Array {
    // arrow-select take takes any integer array; UInt64 fits all
    // non-negative i64 indices. Negative → treated as out-of-range
    // via the validity mask (use None for negatives).
    let v: Vec<Option<u64>> = values
        .into_iter()
        .map(|x| match x {
            Some(i) if i >= 0 => Some(i as u64),
            _ => None,
        })
        .collect();
    UInt64Array::from(v)
}

fn err_other(e: impl std::fmt::Display) -> wit::ComputeError {
    wit::ComputeError::Other(e.to_string())
}

// ── Binary arithmetic dispatch ─────────────────────────────────────

fn dispatch_arith(op: wit::BinaryOp, lhs: ArrayRef, rhs: ArrayRef) -> Result<ArrayRef, wit::ComputeError> {
    let out = match op {
        wit::BinaryOp::Add => add(&lhs, &rhs),
        wit::BinaryOp::Sub => sub(&lhs, &rhs),
        wit::BinaryOp::Mul => mul(&lhs, &rhs),
        wit::BinaryOp::Div => div(&lhs, &rhs),
    };
    out.map_err(err_other)
}

fn dispatch_compare(op: wit::CompareOp, lhs: ArrayRef, rhs: ArrayRef) -> Result<BooleanArray, wit::ComputeError> {
    let out = match op {
        wit::CompareOp::Eq => eq(&lhs, &rhs),
        wit::CompareOp::Ne => neq(&lhs, &rhs),
        wit::CompareOp::Lt => lt(&lhs, &rhs),
        wit::CompareOp::Le => lt_eq(&lhs, &rhs),
        wit::CompareOp::Gt => gt(&lhs, &rhs),
        wit::CompareOp::Ge => gt_eq(&lhs, &rhs),
    };
    out.map_err(err_other)
}

// arrow-arith's div coerces inputs to float64 when dividing integers;
// pyarrow_lite's pure-Python path does the same (returns float), so
// detecting and re-narrowing for int / int -> int is not necessary
// here. The caller can cast if it wants int division.

impl wit::Guest for ArrowComputeTyped {
    fn binary_int64(
        op: wit::BinaryOp,
        lhs: Vec<Option<i64>>,
        rhs: Vec<Option<i64>>,
    ) -> Result<Vec<Option<i64>>, wit::ComputeError> {
        if lhs.len() != rhs.len() {
            return Err(wit::ComputeError::InvalidArgument(format!(
                "length mismatch: {} vs {}", lhs.len(), rhs.len()
            )));
        }
        let lhs_arr: ArrayRef = Arc::new(to_int64_array(lhs));
        let rhs_arr: ArrayRef = Arc::new(to_int64_array(rhs));
        let result = dispatch_arith(op, lhs_arr, rhs_arr)?;
        // arrow-arith's div on Int64Array returns Int64; add/sub/mul too.
        // Float promotion only happens if one input is float — not our case.
        if result.data_type() != &DataType::Int64 {
            return Err(wit::ComputeError::TypeMismatch(format!(
                "expected int64 result, got {:?}", result.data_type()
            )));
        }
        Ok(from_int64_array(result.as_ref()))
    }

    fn binary_float64(
        op: wit::BinaryOp,
        lhs: Vec<Option<f64>>,
        rhs: Vec<Option<f64>>,
    ) -> Result<Vec<Option<f64>>, wit::ComputeError> {
        if lhs.len() != rhs.len() {
            return Err(wit::ComputeError::InvalidArgument(format!(
                "length mismatch: {} vs {}", lhs.len(), rhs.len()
            )));
        }
        let lhs_arr: ArrayRef = Arc::new(to_float64_array(lhs));
        let rhs_arr: ArrayRef = Arc::new(to_float64_array(rhs));
        let result = dispatch_arith(op, lhs_arr, rhs_arr)?;
        Ok(from_float64_array(result.as_ref()))
    }

    fn scalar_int64(
        op: wit::BinaryOp,
        lhs: Vec<Option<i64>>,
        rhs: i64,
    ) -> Result<Vec<Option<i64>>, wit::ComputeError> {
        let n = lhs.len();
        let rhs_vec = vec![Some(rhs); n];
        Self::binary_int64(op, lhs, rhs_vec)
    }

    fn scalar_float64(
        op: wit::BinaryOp,
        lhs: Vec<Option<f64>>,
        rhs: f64,
    ) -> Result<Vec<Option<f64>>, wit::ComputeError> {
        let n = lhs.len();
        let rhs_vec = vec![Some(rhs); n];
        Self::binary_float64(op, lhs, rhs_vec)
    }

    fn compare_int64(
        op: wit::CompareOp,
        lhs: Vec<Option<i64>>,
        rhs: Vec<Option<i64>>,
    ) -> Result<Vec<Option<bool>>, wit::ComputeError> {
        if lhs.len() != rhs.len() {
            return Err(wit::ComputeError::InvalidArgument(format!(
                "length mismatch: {} vs {}", lhs.len(), rhs.len()
            )));
        }
        let lhs_arr: ArrayRef = Arc::new(to_int64_array(lhs));
        let rhs_arr: ArrayRef = Arc::new(to_int64_array(rhs));
        let out = dispatch_compare(op, lhs_arr, rhs_arr)?;
        Ok(from_bool_array(&out))
    }

    fn compare_int64_scalar(
        op: wit::CompareOp,
        lhs: Vec<Option<i64>>,
        rhs: i64,
    ) -> Result<Vec<Option<bool>>, wit::ComputeError> {
        let n = lhs.len();
        let rhs_vec = vec![Some(rhs); n];
        Self::compare_int64(op, lhs, rhs_vec)
    }

    fn compare_float64(
        op: wit::CompareOp,
        lhs: Vec<Option<f64>>,
        rhs: Vec<Option<f64>>,
    ) -> Result<Vec<Option<bool>>, wit::ComputeError> {
        if lhs.len() != rhs.len() {
            return Err(wit::ComputeError::InvalidArgument(format!(
                "length mismatch: {} vs {}", lhs.len(), rhs.len()
            )));
        }
        let lhs_arr: ArrayRef = Arc::new(to_float64_array(lhs));
        let rhs_arr: ArrayRef = Arc::new(to_float64_array(rhs));
        let out = dispatch_compare(op, lhs_arr, rhs_arr)?;
        Ok(from_bool_array(&out))
    }

    fn compare_float64_scalar(
        op: wit::CompareOp,
        lhs: Vec<Option<f64>>,
        rhs: f64,
    ) -> Result<Vec<Option<bool>>, wit::ComputeError> {
        let n = lhs.len();
        let rhs_vec = vec![Some(rhs); n];
        Self::compare_float64(op, lhs, rhs_vec)
    }

    fn agg_int64(
        op: wit::AggOp,
        values: Vec<Option<i64>>,
    ) -> Result<Option<i64>, wit::ComputeError> {
        let arr = to_int64_array(values);
        Ok(match op {
            wit::AggOp::Sum  => sum(&arr),
            wit::AggOp::Min  => min(&arr),
            wit::AggOp::Max  => max(&arr),
            wit::AggOp::Mean => {
                // arrow-arith doesn't expose mean directly for int; compute it.
                let s = sum(&arr);
                let n = (0..arr.len()).filter(|i| !arr.is_null(*i)).count() as i64;
                if n == 0 { None } else { s.map(|v| v / n) }
            }
        })
    }

    fn agg_float64(
        op: wit::AggOp,
        values: Vec<Option<f64>>,
    ) -> Result<Option<f64>, wit::ComputeError> {
        let arr = to_float64_array(values);
        Ok(match op {
            wit::AggOp::Sum  => sum(&arr),
            wit::AggOp::Min  => min(&arr),
            wit::AggOp::Max  => max(&arr),
            wit::AggOp::Mean => {
                let s = sum(&arr);
                let n = (0..arr.len()).filter(|i| !arr.is_null(*i)).count() as f64;
                if n == 0.0 { None } else { s.map(|v| v / n) }
            }
        })
    }

    fn count_int64(values: Vec<Option<i64>>) -> u64 {
        values.iter().filter(|v| v.is_some()).count() as u64
    }

    fn count_float64(values: Vec<Option<f64>>) -> u64 {
        values.iter().filter(|v| v.is_some()).count() as u64
    }

    fn filter_int64(
        values: Vec<Option<i64>>,
        mask: Vec<Option<bool>>,
    ) -> Result<Vec<Option<i64>>, wit::ComputeError> {
        let arr = to_int64_array(values);
        let m = boolean_from(mask);
        let out = filter(&arr, &m).map_err(err_other)?;
        Ok(from_int64_array(out.as_ref()))
    }

    fn filter_float64(
        values: Vec<Option<f64>>,
        mask: Vec<Option<bool>>,
    ) -> Result<Vec<Option<f64>>, wit::ComputeError> {
        let arr = to_float64_array(values);
        let m = boolean_from(mask);
        let out = filter(&arr, &m).map_err(err_other)?;
        Ok(from_float64_array(out.as_ref()))
    }

    fn filter_bool(
        values: Vec<Option<bool>>,
        mask: Vec<Option<bool>>,
    ) -> Result<Vec<Option<bool>>, wit::ComputeError> {
        let arr = to_bool_array(values);
        let m = boolean_from(mask);
        let out = filter(&arr, &m).map_err(err_other)?;
        Ok(from_bool_array(out.as_any().downcast_ref::<BooleanArray>().expect("bool")))
    }

    fn filter_string(
        values: Vec<Option<String>>,
        mask: Vec<Option<bool>>,
    ) -> Result<Vec<Option<String>>, wit::ComputeError> {
        let arr = to_string_array(values);
        let m = boolean_from(mask);
        let out = filter(&arr, &m).map_err(err_other)?;
        Ok(from_string_array(out.as_ref()))
    }

    fn take_int64(
        values: Vec<Option<i64>>,
        indices: Vec<Option<i64>>,
    ) -> Result<Vec<Option<i64>>, wit::ComputeError> {
        let arr = to_int64_array(values);
        let idx = vec_to_int64_indices(indices);
        let out = take(&arr, &idx, None).map_err(err_other)?;
        Ok(from_int64_array(out.as_ref()))
    }

    fn take_float64(
        values: Vec<Option<f64>>,
        indices: Vec<Option<i64>>,
    ) -> Result<Vec<Option<f64>>, wit::ComputeError> {
        let arr = to_float64_array(values);
        let idx = vec_to_int64_indices(indices);
        let out = take(&arr, &idx, None).map_err(err_other)?;
        Ok(from_float64_array(out.as_ref()))
    }

    fn take_bool(
        values: Vec<Option<bool>>,
        indices: Vec<Option<i64>>,
    ) -> Result<Vec<Option<bool>>, wit::ComputeError> {
        let arr = to_bool_array(values);
        let idx = vec_to_int64_indices(indices);
        let out = take(&arr, &idx, None).map_err(err_other)?;
        Ok(from_bool_array(out.as_any().downcast_ref::<BooleanArray>().expect("bool")))
    }

    fn take_string(
        values: Vec<Option<String>>,
        indices: Vec<Option<i64>>,
    ) -> Result<Vec<Option<String>>, wit::ComputeError> {
        let arr = to_string_array(values);
        let idx = vec_to_int64_indices(indices);
        let out = take(&arr, &idx, None).map_err(err_other)?;
        Ok(from_string_array(out.as_ref()))
    }

    fn cast_int64_to_float64(values: Vec<Option<i64>>) -> Vec<Option<f64>> {
        let arr = to_int64_array(values);
        let out = cast(&arr, &DataType::Float64).expect("int64 -> float64 cast cannot fail");
        from_float64_array(out.as_ref())
    }

    fn cast_float64_to_int64(
        values: Vec<Option<f64>>,
    ) -> Result<Vec<Option<i64>>, wit::ComputeError> {
        let arr = to_float64_array(values);
        let out = cast(&arr, &DataType::Int64).map_err(err_other)?;
        Ok(from_int64_array(out.as_ref()))
    }

    fn cast_int64_to_string(values: Vec<Option<i64>>) -> Vec<Option<String>> {
        let arr = to_int64_array(values);
        let out = cast(&arr, &DataType::Utf8).expect("int64 -> utf8 cast cannot fail");
        from_string_array(out.as_ref())
    }

    fn cast_float64_to_string(values: Vec<Option<f64>>) -> Vec<Option<String>> {
        let arr = to_float64_array(values);
        let out = cast(&arr, &DataType::Utf8).expect("float64 -> utf8 cast cannot fail");
        from_string_array(out.as_ref())
    }

    fn binary_bool(
        op: wit::BoolOp,
        lhs: Vec<Option<bool>>,
        rhs: Vec<Option<bool>>,
    ) -> Result<Vec<Option<bool>>, wit::ComputeError> {
        if lhs.len() != rhs.len() {
            return Err(wit::ComputeError::InvalidArgument(format!(
                "length mismatch: {} vs {}", lhs.len(), rhs.len()
            )));
        }
        let l = to_bool_array(lhs);
        let r = to_bool_array(rhs);
        let out = match op {
            wit::BoolOp::AndKleene => and_kleene(&l, &r).map_err(err_other)?,
            wit::BoolOp::OrKleene => or_kleene(&l, &r).map_err(err_other)?,
            wit::BoolOp::Xor => {
                // arrow-arith doesn't ship a Kleene xor; compute via
                // and/or composition. xor(a,b) = (a OR b) AND NOT (a AND b).
                let or_v = or_kleene(&l, &r).map_err(err_other)?;
                let and_v = and_kleene(&l, &r).map_err(err_other)?;
                let not_and = bool_not(&and_v).map_err(err_other)?;
                and_kleene(&or_v, &not_and).map_err(err_other)?
            }
        };
        Ok(from_bool_array(&out))
    }

    fn invert_bool(values: Vec<Option<bool>>) -> Result<Vec<Option<bool>>, wit::ComputeError> {
        let arr = to_bool_array(values);
        let out = bool_not(&arr).map_err(err_other)?;
        Ok(from_bool_array(&out))
    }

    fn bitwise_int64(
        op: wit::BitwiseOp,
        lhs: Vec<Option<i64>>,
        rhs: Vec<Option<i64>>,
    ) -> Result<Vec<Option<i64>>, wit::ComputeError> {
        if lhs.len() != rhs.len() {
            return Err(wit::ComputeError::InvalidArgument(format!(
                "length mismatch: {} vs {}", lhs.len(), rhs.len()
            )));
        }
        let l = to_int64_array(lhs);
        let r = to_int64_array(rhs);
        let out = match op {
            wit::BitwiseOp::And => bitwise_and(&l, &r).map_err(err_other)?,
            wit::BitwiseOp::Or => bitwise_or(&l, &r).map_err(err_other)?,
            wit::BitwiseOp::Xor => bitwise_xor(&l, &r).map_err(err_other)?,
        };
        Ok(from_int64_array(&out))
    }

    fn bitwise_not_int64(
        values: Vec<Option<i64>>,
    ) -> Result<Vec<Option<i64>>, wit::ComputeError> {
        let arr = to_int64_array(values);
        let out = bitwise_not(&arr).map_err(err_other)?;
        Ok(from_int64_array(&out))
    }
}
