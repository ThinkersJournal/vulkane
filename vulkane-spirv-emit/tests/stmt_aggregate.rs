// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 9h: whole-aggregate statements and `MatVec` lower as the scalar statements they stand for, and `Sleep`
//! emits nothing.

use unpopped::backend::Backend;
use unpopped::kernel::check_kernel;
use vulkane_spirv_emit::SpirV;
use vulkane_test_support::stmt_kernel;

fn same_code(pairs: &[(&str, unpopped::kernel::KernelFn, unpopped::kernel::KernelFn)]) {
    for (label, plain, other) in pairs {
        for k in [plain, other] {
            check_kernel(k).unwrap_or_else(|e| panic!("{label}: checker-valid: {e:?}"));
        }
        let a = SpirV
            .lower_kernel(plain)
            .unwrap_or_else(|e| panic!("{label}: the plain kernel must lower: {e:?}"));
        let b = SpirV
            .lower_kernel(other)
            .unwrap_or_else(|e| panic!("{label}: the other kernel must lower: {e:?}"));
        assert_eq!(format!("{a:?}"), format!("{b:?}"), "{label}");
    }
}

#[test]
fn a_whole_aggregate_statement_lowers_as_its_scalar_statements() {
    let pairs = stmt_kernel::aggregate_pairs();
    same_code(&pairs);
    // The control: the two plain kernels differ, so equality above is not between constants.
    let one = SpirV.lower_kernel(&pairs[0].1).expect("lowers");
    let other = SpirV.lower_kernel(&pairs[1].1).expect("lowers");
    assert_ne!(format!("{one:?}"), format!("{other:?}"));
}

#[test]
fn a_sleep_emits_nothing() {
    same_code(&stmt_kernel::sleep_pairs());
}

#[test]
fn a_matvec_lowers_as_the_scalar_loop() {
    same_code(&stmt_kernel::matvec_pairs());
}

/// The rewritten kernel computes what the `MatVec` statement computes, by unpopped's CPU oracle.
#[test]
fn the_matvec_rewrite_agrees_with_the_oracle() {
    use unpopped::oracle::TypedBuffer;
    use unpopped::oracle::kernel_eval::KernelArg;
    use unpopped::oracle::kernel_launch::run_launch;

    let (_, _, statement) = &stmt_kernel::matvec_pairs()[0];
    let rewritten = vulkane_kernel_text::rewrite_statements(statement).expect("rewrites");
    assert_ne!(
        rewritten.as_ref(),
        statement,
        "the control: it was rewritten"
    );
    let run = |k: &unpopped::kernel::KernelFn| {
        let f = |data: &[f32]| {
            let len = i64::try_from(data.len()).expect("short");
            KernelArg::Buffer(TypedBuffer::from_f32(&[len], data))
        };
        let mut args = [
            f(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            f(&[10.0, 100.0, 1000.0]),
            f(&[0.5, 0.25]),
            f(&[0.0, 0.0]),
            KernelArg::Int(0),
        ];
        run_launch(k, &mut args).expect("the kernel runs");
        let KernelArg::Buffer(y) = &args[3] else {
            panic!("the result stays a buffer");
        };
        y.to_f64_vec()
    };
    assert_eq!(run(statement), [3210.5, 6540.25]);
    assert_eq!(run(&rewritten), run(statement));
}
