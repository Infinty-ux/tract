use tract_core::ops::array::Gather;
use tract_core::ops::change_axes::AxisOp;

use crate::infer::*;
use crate::internal::*;

/// Selects features on the last axis using a flat list of indices.
/// A vector represents a single sample and produces one row.
#[derive(Debug, Clone, new, Default, Hash, PartialEq, Eq)]
pub struct ArrayFeatureExtractor;

impl Expansion for ArrayFeatureExtractor {
    fn name(&self) -> StaticName {
        "ArrayFeatureExtractor".into()
    }

    fn wire(
        &self,
        prefix: &str,
        model: &mut TypedModel,
        inputs: &[OutletId],
    ) -> TractResult<TVec<OutletId>> {
        let mut data = inputs[0];
        let mut indices = inputs[1];
        let rank = model.outlet_fact(data)?.rank();
        ensure!(rank > 0, "ArrayFeatureExtractor expects at least one data axis");
        if rank == 1 {
            data = model.wire_node(format!("{prefix}.batch"), AxisOp::Add(0), &[data])?[0];
        }
        let shape = &model.outlet_fact(indices)?.shape;
        if shape.rank() != 1 {
            let flatten = AxisOp::Reshape(0, shape.to_tvec(), tvec!(shape.volume()));
            indices = model.wire_node(format!("{prefix}.indices"), flatten, &[indices])?[0];
        }
        let gather = Gather { axis: rank.max(2) - 1, output_type: None };
        model.wire_node(prefix, gather, &[data, indices])
    }

    fn rules<'r, 'p: 'r, 's: 'r>(
        &'s self,
        s: &mut Solver<'r>,
        inputs: &'p [TensorProxy],
        outputs: &'p [TensorProxy],
    ) -> InferenceResult {
        check_input_arity(inputs, 2)?;
        check_output_arity(outputs, 1)?;
        s.equals(&inputs[0].datum_type, &outputs[0].datum_type)?;
        s.equals(&inputs[1].datum_type, i64::datum_type())?;
        s.given(&inputs[0].rank, move |s, rank| {
            ensure!(rank > 0, "ArrayFeatureExtractor expects at least one data axis");
            s.equals(&outputs[0].rank, rank.max(2))?;
            if rank == 1 {
                s.equals(&outputs[0].shape[0], 1.to_dim())?;
            }
            for axis in 0..rank as usize - 1 {
                s.equals(&outputs[0].shape[axis], &inputs[0].shape[axis])?;
            }
            s.given(&inputs[1].shape, move |s, shape| {
                s.equals(
                    &outputs[0].shape[rank.max(2) as usize - 1],
                    shape.iter().product::<TDim>(),
                )
            })
        })
    }
}
