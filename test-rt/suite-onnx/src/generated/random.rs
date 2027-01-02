use infra::{Test, TestSuite};
use tract_hir::internal::*;
use tract_onnx::pb::attribute_proto::AttributeType;
use tract_onnx::pb::*;

#[derive(Debug, Clone)]
struct RandomLike {
    op: &'static str,
    name: &'static str,
    dt: DatumType,
}

impl Test for RandomLike {
    fn run_with_approx(
        &self,
        _id: &str,
        runtime: &dyn Runtime,
        _approx: Approximation,
    ) -> TractResult<()> {
        let x = tensor2(&[[1f32, 2., 3.], [4., 5., 6.]]);
        let mut node = NodeProto {
            name: self.name.into(),
            op_type: self.op.into(),
            input: vec!["x".into()],
            output: vec!["y".into()],
            ..Default::default()
        };
        if self.dt == DatumType::F16 {
            node.attribute.push(super::int_attr("dtype", 10));
        }
        if self.op == "RandomNormalLike" {
            node.attribute.push(AttributeProto {
                name: "mean".into(),
                r#type: AttributeType::Float as i32,
                f: 3.,
                ..Default::default()
            });
        }
        let graph = GraphProto {
            input: vec![super::info("x", &x)],
            output: vec![ValueInfoProto { name: "y".into(), ..Default::default() }],
            node: vec![node],
            ..Default::default()
        };
        let proto = ModelProto {
            ir_version: 8,
            graph: Some(graph),
            opset_import: vec![OperatorSetIdProto { domain: "".into(), version: 20 }],
            ..Default::default()
        };
        let model = tract_onnx::onnx().model_for_proto_model(&proto)?.into_typed()?;
        let outputs = runtime.prepare(model)?.run(tvec!(x.into_tvalue()))?;
        let y = &outputs[0];
        ensure!(y.shape() == [2, 3] && y.datum_type() == self.dt);
        let values = y.cast_to::<f32>()?;
        for v in values.try_as_plain_ram()?.as_slice::<f32>()? {
            ensure!(v.is_finite());
            if self.op == "RandomUniformLike" {
                ensure!((0.0..=1.0).contains(v));
            }
        }
        Ok(())
    }
}

pub fn suite() -> TestSuite {
    let mut suite = TestSuite::default();
    for (label, op) in [("uniform", "RandomUniformLike"), ("normal", "RandomNormalLike")] {
        suite.add_test(label, RandomLike { op, name: "noise", dt: DatumType::F32 });
        suite.add_test(
            format!("{label}_f16"),
            RandomLike { op, name: "noiseLike", dt: DatumType::F16 },
        );
    }
    suite
}
