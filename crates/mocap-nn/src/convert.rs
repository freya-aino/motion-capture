//! Conversions between the framework-neutral `TensorF32` and Burn tensors.

use burn::tensor::{Device, Tensor, TensorData};
use mocap_data::TensorF32;

pub fn to_burn<const D: usize>(t: &TensorF32, device: &Device) -> Tensor<D> {
    assert_eq!(
        t.shape().len(),
        D,
        "rank mismatch converting {:?}",
        t.shape()
    );
    Tensor::from_data(
        TensorData::new(t.data().to_vec(), t.shape().to_vec()),
        device,
    )
}

pub fn from_burn<const D: usize>(t: Tensor<D>) -> TensorF32 {
    let data = t.into_data().convert::<f32>();
    let shape = data.shape().to_vec();
    TensorF32::new(shape, data.try_to_vec::<f32>().expect("f32 tensor data"))
        .expect("consistent tensor data")
}
