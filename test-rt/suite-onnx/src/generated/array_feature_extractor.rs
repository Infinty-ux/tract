use infra::{Test, TestSuite};
use tract_hir::internal::*;
use tract_onnx::pb::NodeProto;

#[derive(Debug, Clone)]
struct Extract {
    data: Tensor,
    indices: Tensor,
    expected: Tensor,
}

impl Test for Extract {
    fn run_with_approx(
        &self,
        _id: &str,
        runtime: &dyn Runtime,
        approx: Approximation,
    ) -> TractResult<()> {
        let node = NodeProto {
            domain: "ai.onnx.ml".into(),
            op_type: "ArrayFeatureExtractor".into(),
            input: vec!["x".into(), "indices".into()],
            output: vec!["y".into()],
            ..Default::default()
        };
        super::check(
            node,
            vec![("x", self.data.clone())],
            vec![("indices", self.indices.clone())],
            vec![self.expected.clone()],
            runtime,
            approx,
        )
    }
}

pub fn suite() -> TestSuite {
    let mut suite = TestSuite::default();
    suite.add_test(
        "vector",
        Extract {
            data: tensor1(&[4f32, 5., 6.]),
            indices: tensor1(&[2i64, 0]),
            expected: tensor2(&[[6f32, 4.]]),
        },
    );
    suite.add_test(
        "matrix_indices",
        Extract {
            data: tensor2(&[[4f32, 5., 6.], [7., 8., 9.]]),
            indices: tensor2(&[[2i64, 0], [1, 2]]),
            expected: tensor2(&[[6f32, 4., 5., 6.], [9., 7., 8., 9.]]),
        },
    );
    suite.add_test(
        "scalar_index",
        Extract {
            data: tensor2(&[[4f32, 5., 6.], [7., 8., 9.]]),
            indices: tensor0(1i64),
            expected: tensor2(&[[5f32], [8.]]),
        },
    );
    suite
}
