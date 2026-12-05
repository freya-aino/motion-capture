//! Sinusoidal positional encodings (port of `legacy/.../torchhelpers.positionalencoding1d`).

#[derive(Debug, thiserror::Error, PartialEq)]
#[error("sin/cos positional encoding needs an even d_model, got {0}")]
pub struct OddDimension(pub usize);

/// `length x d_model` row-major table:
/// `pe[p, 2i] = sin(p * f_i)`, `pe[p, 2i+1] = cos(p * f_i)`, `f_i = exp(-2i * ln(10000) / d_model)`.
pub fn positional_encoding_1d(d_model: usize, length: usize) -> Result<Vec<f32>, OddDimension> {
    if !d_model.is_multiple_of(2) {
        return Err(OddDimension(d_model));
    }
    let mut pe = vec![0f32; length * d_model];
    for p in 0..length {
        for i in 0..d_model / 2 {
            let freq = (-((2 * i) as f32) * (10000f32.ln() / d_model as f32)).exp();
            pe[p * d_model + 2 * i] = (p as f32 * freq).sin();
            pe[p * d_model + 2 * i + 1] = (p as f32 * freq).cos();
        }
    }
    Ok(pe)
}

/// Smallest even number `>= x` (legacy `make_even`): the encoding is built at an even size and
/// cropped, so odd dims/lengths are supported.
pub fn make_even(x: usize) -> usize {
    x + x % 2
}

/// Constant table of the transformer blocks, `[dims, length]` row-major.
///
/// Faithful port of the legacy `PyramidTransformer`/`LL_LM_Attention` tables:
/// `positionalencoding1d(make_even(length), make_even(dims))[:dims, :length]`. Note the legacy
/// argument order: `d_model` is the **length** and the sinusoid index runs over the
/// **channels**, so frequencies depend on the sequence length. This is probably unintended but
/// it is what the trained prototype used; changing it is a modelling decision, not a port.
pub fn pyramid_positional_table(dims: usize, length: usize) -> Vec<f32> {
    let (d_model, rows) = (make_even(length), make_even(dims));
    let pe = positional_encoding_1d(d_model, rows).expect("make_even guarantees an even dimension"); // [rows, d_model]
    let mut out = vec![0f32; dims * length];
    for c in 0..dims {
        out[c * length..(c + 1) * length].copy_from_slice(&pe[c * d_model..c * d_model + length]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values() {
        let pe = positional_encoding_1d(4, 3).unwrap();
        // position 0: sin(0)=0, cos(0)=1 for every frequency
        assert_eq!(&pe[0..4], &[0.0, 1.0, 0.0, 1.0]);
        // position 1, first frequency is 1: sin(1), cos(1)
        assert!((pe[4] - 1f32.sin()).abs() < 1e-6 && (pe[5] - 1f32.cos()).abs() < 1e-6);
        // second frequency is 10000^(-2/4) = 0.01
        assert!((pe[6] - 0.01f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn odd_dimension_is_rejected() {
        assert_eq!(positional_encoding_1d(5, 2), Err(OddDimension(5)));
    }

    #[test]
    fn pyramid_table_follows_legacy_argument_order_and_crops() {
        let t = pyramid_positional_table(3, 5);
        assert_eq!(t.len(), 15);
        // legacy: pe(d_model = 6, length = 4), cropped to [3, 5]
        let full = positional_encoding_1d(6, 4).unwrap();
        assert_eq!(t[2 * 5 + 4], full[2 * 6 + 4]); // row (channel) 2, column (position) 4
        assert_eq!(&t[0..5], &full[0..5]);
    }

    /// DELIBERATE QUIRK -- DO NOT "FIX".
    ///
    /// The legacy `PyramidTransformer`/`LL_LM_Attention` tables call
    /// `positionalencoding1d(length, dims)`: the arguments are swapped, so `d_model` is the
    /// **sequence length** and the sinusoid index runs over the **channels**. The frequencies
    /// therefore depend on the sequence length rather than on the model width, which is almost
    /// certainly not what was intended -- but it is what the trained prototype used, so the
    /// ported weights are only meaningful against this table. "Fixing" the argument order is a
    /// modelling decision that invalidates those weights, not a bug fix (mocap-burn SPEC.md,
    /// "Known legacy quirks found while porting").
    ///
    /// The three assertions below pin the quirk from three directions: the frequency depends on
    /// the length, it does *not* depend on the width, and the table is the transpose of what a
    /// conventional (dims-as-`d_model`) encoding would give.
    #[test]
    fn pyramid_table_frequencies_depend_on_length_not_width_which_is_the_intended_quirk() {
        let dims = 8;
        // 1. Same width, different length => different values. Under a conventional encoding
        //    the per-channel frequencies would be identical and only the number of positions
        //    would change, so column 1 of channel 2 would agree.
        let short = pyramid_positional_table(dims, 16);
        let long = pyramid_positional_table(dims, 64);
        // Column 2 is the i = 1 term, the first whose frequency involves `d_model` at all.
        let (c, p) = (2usize, 2usize);
        assert_ne!(
            short[c * 16 + p],
            long[c * 64 + p],
            "the frequency must depend on the sequence length (the swapped argument)"
        );

        // 2. Same length, different width => the shared entries are identical, because the
        //    width does not enter the frequency at all.
        let narrow = pyramid_positional_table(4, 16);
        let wide = pyramid_positional_table(16, 16);
        for channel in 0..4 {
            assert_eq!(
                &narrow[channel * 16..(channel + 1) * 16],
                &wide[channel * 16..(channel + 1) * 16],
                "channel {channel} must not depend on the table's width"
            );
        }

        // 3. Spelled out against the primitive: the table is `pe(d_model = length)` read with
        //    the channel as the *position* index, i.e. the transpose of the conventional table.
        let (dims, length) = (6usize, 10usize);
        let quirky = pyramid_positional_table(dims, length);
        let legacy = positional_encoding_1d(length, dims).expect("both even");
        let conventional = positional_encoding_1d(dims, length).expect("both even");
        for c in 0..dims {
            for p in 0..length {
                assert_eq!(quirky[c * length + p], legacy[c * length + p]);
            }
        }
        // And it is genuinely a different table from the conventional one (same element count).
        assert_eq!(quirky.len(), conventional.len());
        assert_ne!(quirky, conventional);
    }

    #[test]
    fn pyramid_table_is_built_at_an_even_size_and_cropped_so_odd_sizes_work() {
        // `make_even` exists because the ported primitive rejects an odd `d_model`; the legacy
        // code builds one row/column too many and crops. Odd dims and odd lengths must not
        // panic and must agree with the cropped even table.
        assert_eq!(make_even(0), 0);
        assert_eq!(make_even(5), 6);
        assert_eq!(make_even(6), 6);
        let t = pyramid_positional_table(5, 7);
        assert_eq!(t.len(), 35);
        let full = positional_encoding_1d(8, 6).expect("even");
        for c in 0..5 {
            for p in 0..7 {
                assert_eq!(t[c * 7 + p], full[c * 8 + p], "channel {c} position {p}");
            }
        }
    }
}
