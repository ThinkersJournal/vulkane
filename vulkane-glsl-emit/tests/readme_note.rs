// SPDX-License-Identifier: MIT OR Apache-2.0
//! The README's declined-statements note must not disappear: it names all fourteen declined statements and their
//! rulings, and tells emitter builders not to lower them.

const README: &str = include_str!("../README.md");

const NAMES: [&str; 14] = [
    "CopyAsync",
    "AsyncCommit",
    "AsyncWait",
    "Collective",
    "CollectiveTuple",
    "MbarInit",
    "MbarArrive",
    "MbarCompleteTx",
    "MbarWait",
    "CopyBulk",
    "Tcgen05Commit",
    "WgmmaWait",
    "CopyUnpack",
    "LaunchGrid",
];

#[test]
fn readme_carries_the_declined_note() {
    for needle in [
        "## Declined by name",
        "do not lower any statement below",
        "434 C",
        "`LaunchGrid`",
        "board 539",
        "`KernelFn::max_depth`",
    ] {
        assert!(README.contains(needle), "README.md lost `{needle}`");
    }
}

#[test]
fn readme_names_every_declined_statement() {
    for name in NAMES {
        assert!(
            README.contains(&format!("`{name}`")),
            "README.md no longer names `{name}`"
        );
    }
}
