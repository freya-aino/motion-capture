//! Named weight tensors (e.g. exported from timm/PyTorch) in the framework-neutral
//! [`TensorF32`] form, read from and written to the `safetensors` format.
//!
//! Layouts are exactly as stored by the exporting framework (PyTorch conventions); adapting
//! them to a framework's own layout is the job of that framework's crate.

use crate::{DataError, TensorF32};
use safetensors::SafeTensors;
use safetensors::tensor::{Dtype, TensorView};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct WeightMap {
    tensors: BTreeMap<String, TensorF32>,
}

fn parse_err(msg: impl ToString) -> DataError {
    DataError::Parse {
        what: "safetensors".into(),
        msg: msg.to_string(),
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x3ff) as u32;
    let magnitude = match exp {
        0 => frac as f32 * 2f32.powi(-24),
        31 if frac == 0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + frac as f32 / 1024.0) * 2f32.powi(exp - 15),
    };
    if sign == 1 { -magnitude } else { magnitude }
}

impl WeightMap {
    pub fn new() -> WeightMap {
        WeightMap::default()
    }

    pub fn insert(&mut self, name: impl Into<String>, tensor: TensorF32) {
        self.tensors.insert(name.into(), tensor);
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn get(&self, name: &str) -> Result<&TensorF32, DataError> {
        self.tensors
            .get(name)
            .ok_or_else(|| DataError::NotFound(format!("weight `{name}`")))
    }

    /// Like [`get`](Self::get) but also checks the shape.
    pub fn get_shaped(&self, name: &str, shape: &[usize]) -> Result<&TensorF32, DataError> {
        let t = self.get(name)?;
        if t.shape() != shape {
            return Err(DataError::Shape(format!(
                "weight `{name}` has shape {:?}, expected {shape:?}",
                t.shape()
            )));
        }
        Ok(t)
    }

    /// Read F32, F16 or BF16 tensors; other dtypes (integer buffers such as BatchNorm's
    /// `num_batches_tracked`) are skipped.
    pub fn from_safetensors(bytes: &[u8]) -> Result<WeightMap, DataError> {
        let st = SafeTensors::deserialize(bytes).map_err(parse_err)?;
        let mut out = WeightMap::new();
        for (name, view) in st.tensors() {
            let raw = view.data();
            let data: Vec<f32> = match view.dtype() {
                Dtype::F32 => raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
                Dtype::F16 => raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                    .collect(),
                Dtype::BF16 => raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
                    .collect(),
                _ => continue,
            };
            out.insert(name, TensorF32::new(view.shape().to_vec(), data)?);
        }
        Ok(out)
    }

    pub fn to_safetensors(&self) -> Result<Vec<u8>, DataError> {
        let bytes: Vec<(&String, Vec<u8>)> = self
            .tensors
            .iter()
            .map(|(k, t)| (k, t.data().iter().flat_map(|v| v.to_le_bytes()).collect()))
            .collect();
        let views: Vec<(&str, TensorView<'_>)> = bytes
            .iter()
            .zip(self.tensors.values())
            .map(|((k, b), t)| {
                TensorView::new(Dtype::F32, t.shape().to_vec(), b).map(|v| (k.as_str(), v))
            })
            .collect::<Result<_, _>>()
            .map_err(parse_err)?;
        safetensors::serialize(views, None).map_err(parse_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_and_checks_shapes() {
        let mut w = WeightMap::new();
        w.insert(
            "a.weight",
            TensorF32::new(vec![2, 3], (0..6).map(|v| v as f32 - 1.5).collect()).unwrap(),
        );
        w.insert("b", TensorF32::new(vec![1], vec![7.0]).unwrap());
        let back = WeightMap::from_safetensors(&w.to_safetensors().unwrap()).unwrap();
        assert_eq!(back, w);
        assert!(back.get_shaped("a.weight", &[2, 3]).is_ok());
        assert!(matches!(
            back.get_shaped("a.weight", &[3, 2]),
            Err(DataError::Shape(_))
        ));
        assert!(matches!(back.get("missing"), Err(DataError::NotFound(_))));
    }

    #[test]
    fn decodes_half_precision() {
        // f16: 1.0 = 0x3c00, -2.0 = 0xc000, 0.5 = 0x3800; bf16: 1.0 = 0x3f80.
        let f16: Vec<u8> = [0x3c00u16, 0xc000, 0x3800]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bf16: Vec<u8> = 0x3f80u16.to_le_bytes().to_vec();
        let views = vec![
            ("h", TensorView::new(Dtype::F16, vec![3], &f16).unwrap()),
            ("b", TensorView::new(Dtype::BF16, vec![1], &bf16).unwrap()),
        ];
        let bytes = safetensors::serialize(views, None).unwrap();
        let w = WeightMap::from_safetensors(&bytes).unwrap();
        assert_eq!(w.get("h").unwrap().data(), &[1.0, -2.0, 0.5]);
        assert_eq!(w.get("b").unwrap().data(), &[1.0]);
    }

    #[test]
    fn rejects_garbage() {
        assert!(WeightMap::from_safetensors(b"nope").is_err());
    }
}
