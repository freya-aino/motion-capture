use crate::DataError;

/// Dense row-major `f32` tensor: a shape and a flat buffer. The only tensor type that crosses
/// the framework boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorF32 {
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl TensorF32 {
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<TensorF32, DataError> {
        let n: usize = shape.iter().product();
        if n != data.len() {
            return Err(DataError::Shape(format!(
                "shape {shape:?} needs {n} elements, got {}",
                data.len()
            )));
        }
        Ok(TensorF32 { shape, data })
    }

    pub fn zeros(shape: Vec<usize>) -> TensorF32 {
        let n = shape.iter().product();
        TensorF32 {
            shape,
            data: vec![0.0; n],
        }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn into_data(self) -> Vec<f32> {
        self.data
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    /// Stack equally shaped tensors along a new leading axis.
    pub fn stack(items: &[TensorF32]) -> Result<TensorF32, DataError> {
        let first = items
            .first()
            .ok_or_else(|| DataError::Shape("cannot stack zero tensors".into()))?;
        let mut data = Vec::with_capacity(first.numel() * items.len());
        for t in items {
            if t.shape != first.shape {
                return Err(DataError::Shape(format!(
                    "cannot stack {:?} with {:?}",
                    first.shape, t.shape
                )));
            }
            data.extend_from_slice(&t.data);
        }
        let mut shape = vec![items.len()];
        shape.extend_from_slice(&first.shape);
        Ok(TensorF32 { shape, data })
    }

    /// The `i`-th slice along the leading axis.
    pub fn row(&self, i: usize) -> &[f32] {
        let stride: usize = self.shape[1..].iter().product();
        &self.data[i * stride..(i + 1) * stride]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_mismatched_length() {
        assert!(TensorF32::new(vec![2, 2], vec![0.0; 3]).is_err());
    }

    #[test]
    fn stack_adds_leading_axis() {
        let a = TensorF32::new(vec![2], vec![1.0, 2.0]).unwrap();
        let b = TensorF32::new(vec![2], vec![3.0, 4.0]).unwrap();
        let s = TensorF32::stack(&[a, b]).unwrap();
        assert_eq!(s.shape(), &[2, 2]);
        assert_eq!(s.row(1), &[3.0, 4.0]);
    }

    #[test]
    fn stack_rejects_ragged() {
        let a = TensorF32::zeros(vec![2]);
        let b = TensorF32::zeros(vec![3]);
        assert!(TensorF32::stack(&[a, b]).is_err());
    }
}
